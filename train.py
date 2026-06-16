# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

import datetime
import shutil
import signal
import tempfile

import lightning as pl
import rootutils
from lightning.pytorch.strategies import FSDPStrategy

rootutils.setup_root(__file__, pythonpath=True)

import wandb

import dotenv

import hydra
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint, RichProgressBar, TQDMProgressBar, EarlyStopping
import os
import torch

dotenv.load_dotenv()

class SMBSafeModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that writes through a local temp file before copying to
    the final destination.

    SMB/CIFS mounts do not support os.replace() (atomic rename), which PyTorch
    and Lightning use internally when writing .ckpt files.  By writing to a
    local temp path first and then doing a plain shutil.copy2(), we avoid the
    rename entirely.
    """

    def _save_checkpoint(self, trainer: pl.Trainer, filepath: str) -> None:
        with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            trainer.save_checkpoint(tmp_path, self.save_weights_only)
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            shutil.copy(tmp_path, filepath)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

from structured.models.femr_models import *
from structured.models.nlp_models import *
from structured.models.pyhealth_models import *
from structured.models.other_models import *
from structured.models.combined_models import *
from structured.models.baseline_models import *
from structured.models.new_models import *
from structured.models.wrapper_module import *


from structured.data import *
from structured.evaluate import evaluate_model
from structured.interpret import interpret_model

import rich
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import warnings
import faulthandler
import traceback
import omegaconf

@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.2")
def main(config: DictConfig):
    # Setup crash handling
    def warning_trace(message, category, filename, lineno, file=None, line=None):
        log = file if hasattr(file, "write") else sys.stderr
        traceback.print_stack(file=log)
        log.write(warnings.formatwarning(message, category, filename, lineno, line))

    # faulthandler.enable(file=sys.stderr, all_threads=True)

    # Set seed
    pl.seed_everything(config.seed)
    # Turn on Ampere stuff
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    _cuda_table = Table(show_header=False, box=None, padding=(0, 1))
    _cuda_table.add_column("Property", style="bold cyan", no_wrap=True)
    _cuda_table.add_column("Value", style="white")
    _cuda_table.add_row("PyTorch version", torch.__version__)
    _cuda_table.add_row("CUDA available", str(torch.cuda.is_available()))
    _cuda_table.add_row("CUDA version", str(torch.version.cuda))
    if torch.cuda.is_available():
        _cuda_table.add_row("Device", torch.cuda.get_device_name())
        _cuda_table.add_row("Device count", str(torch.cuda.device_count()))
        _cuda_table.add_row("Device ID", str(torch.cuda.current_device()))
        _cuda_table.add_row("Capability", str(torch.cuda.get_device_capability()))
        _cuda_table.add_row("Total memory", f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        _cuda_table.add_row("cuDNN version", str(torch.backends.cudnn.version()))
        _cuda_table.add_row("TF32 matmul", str(torch.backends.cuda.matmul.allow_tf32))
    Console().print(Panel(_cuda_table, title="[bold blue]CUDA[/bold blue]", border_style="blue"))

    data_module = eval(config.model.data_module)(config)
    if isinstance(data_module, MEDSDataModule):
        data_module.prepare_data()
    lm = eval(config.model.lightning_module)
    is_pretraining = (lm == WrapperPretrainingLightningModule)

    save_from_checkpoint = config.save_from_checkpoint if "save_from_checkpoint" in config else None

    limit_train_batches = config.model.limit_train_batches
    limit_val_batches = config.model.limit_val_batches
    limit_test_batches = config.model.limit_test_batches

    if config.profile:
        profiler = pl.pytorch.profilers.PyTorchProfiler(
            dirpath=config.paths.logs,
            filename=f"{config.model.lightning_module}.profiler.out",
            export_to_chrome=True,
            sort_by_key="cpu_time_total"
        )
    else:
        profiler = None


    checkpoint_every_epoch = config.get("checkpoint_every_epoch", False)
    do_checkpoint = config.model.get("checkpoint", True) and not config.debug and not config.profile
    checkpoint_callback = SMBSafeModelCheckpoint(
        dirpath=os.path.join(config.paths.checkpoints, "backups"),
        save_on_train_epoch_end=do_checkpoint or checkpoint_every_epoch,
        save_top_k=1 if (do_checkpoint or checkpoint_every_epoch) else 0,
        save_weights_only=True,
    )
    progress_bar = RichProgressBar() if not config.debug else TQDMProgressBar()
    callbacks = [checkpoint_callback, progress_bar]

    max_tokens = config.model.get("max_tokens", None)
    if max_tokens is not None and is_pretraining:
        callbacks.append(TokenBudgetCallback(max_tokens))

    if limit_val_batches > 0 and not config.debug and not config.profile and isinstance(data_module, AnnotatedNotesDataModule):
        early_stop = EarlyStopping(monitor="val/loss_epoch", patience=2, mode="min", verbose=True)
        callbacks.append(early_stop)
        pass

    early_stop_metric = config.model.get("early_stopping", None)
    posttrain_with_early_stop = (lm == WrapperPosttrainingLightningModule and early_stop_metric is not None)
    if early_stop_metric is not None and isinstance(data_module, MEDSDataModule) and (posttrain_with_early_stop or not (lm == WrapperPosttrainingLightningModule or lm == WrapperPretrainingLightningModule)):
        limit_val_batches = 1.0 if limit_val_batches == 0 else limit_val_batches
        mode = "min" if "loss" in early_stop_metric else "max"
        early_stop = EarlyStopping(monitor=f"val/{early_stop_metric}", patience=1, mode=mode, verbose=True, strict=False)
        callbacks.append(early_stop)


    if (config.debug or config.profile): # and config.model.get("train_schedule", None) != "few-shot":
        limit_train_batches = 100
        limit_val_batches = 100
        limit_test_batches = 100

    strategy = "auto"
    # Are there multiple GPUs?
    if torch.cuda.device_count() > 1:
        strategy = FSDPStrategy()
        print(f"Using FSDP strategy with {torch.cuda.device_count()} GPUs")

    trainer = pl.Trainer(
        max_epochs=config.model.max_epochs, #if not config.debug else 1,
        accumulate_grad_batches=config.train.accumulate_grad_batches,
        profiler=profiler,
        limit_train_batches=limit_train_batches,
        limit_val_batches=limit_val_batches,
        limit_test_batches=limit_test_batches,
        accelerator=config.accelerator if "accelerator" in config else "auto",
        precision=config.model.precision if "precision" in config.model else "32-true",
        callbacks=callbacks,
        strategy=strategy,
        #detect_anomaly=True, Doesn't work?
        gradient_clip_val=config.model.gradient_clip_val if "gradient_clip_val" in config.model else None,
    )

    if save_from_checkpoint is not None:
        checkpoint_path = os.path.join(config.paths.checkpoints, config.save_from_checkpoint)
        if os.path.exists(checkpoint_path.replace(".ckpt", "_config.yaml")):
            with open(checkpoint_path.replace(".ckpt", "_config.yaml"), "r") as f:
                checkpoint_config = OmegaConf.load(f)
        else:
            checkpoint_config = config
        checkpoint_config.paths = config.paths

        model = lm.load_from_checkpoint(checkpoint_path, config=config)
        nice_name = model.checkpoint_name()
        logger = WandbLogger(
            checkpoint_name=nice_name,
            project=config.logging.project,
            reinit="create_new",
        )
        profiler = None
        limit_train_batches = None
        limit_val_batches = None
        limit_test_batches = None
        trainer.logger = logger
    else:
        with trainer.init_module():
            print(f"Accelerator: {trainer.accelerator}")
            model = lm(config)
            nice_name = model.checkpoint_name()
            checkpoint_callback.filename = nice_name
            if is_pretraining and do_checkpoint:
                pretrain_epoch_ckpt = SMBSafeModelCheckpoint(
                    dirpath=os.path.join(config.paths.checkpoints, "backups"),
                    filename=nice_name + "_{epoch}",
                    save_on_train_epoch_end=True,
                    save_weights_only=True,
                    save_top_k=-1,
                )
                trainer.callbacks.append(pretrain_epoch_ckpt)
            if not config.debug:
                logger = WandbLogger(
                    checkpoint_name=nice_name,
                    project=config.logging.project,
                    name=nice_name,
                    reinit="create_new",
                )

                # Add hyperparameters to wandb
                if config.model.get("posttrain", False) == False:
                    checkpoint_hparams = {k: v for k, v in config.logging.hyperparameters.items()}
                    logger.log_hyperparams(checkpoint_hparams)
                # logger = TensorBoardLogger(config.paths.logs,
                #                            name=nice_name)
                trainer.logger = logger

    try:
        if not save_from_checkpoint and not config.get("zero_shot", False):
            # warnings.showwarning = warning_trace
            # warnings.simplefilter("always")
            trainer.fit(model, data_module)
        else:
            data_module.prepare_data()

        print(f"Checkpoint: {config.model.checkpoint}")
        if not config.debug and config.model.checkpoint and not save_from_checkpoint:
            save_path = os.path.join(config.paths.checkpoints, nice_name + ".ckpt")
            config_path = os.path.join(config.paths.checkpoints, nice_name + "_config.yaml")
            try:
                # Write to a local temp file first to avoid SMB os.replace() failures,
                # then copy to the final destination with a plain file copy.
                with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as tmp:
                    tmp_path = tmp.name
                try:
                    trainer.save_checkpoint(tmp_path)
                    shutil.copy(tmp_path, save_path)
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
                config_to_save = config
                if is_pretraining and not config.debug and hasattr(trainer, "logger") and trainer.logger is not None:
                    try:
                        config_to_save = OmegaConf.merge(config, {"wandb_id": trainer.logger.experiment.id})
                    except Exception:
                        pass
                with open(config_path, "w") as f:
                    OmegaConf.save(config_to_save, f)
                print(f"Saved checkpoint to {save_path}")
            except OSError as e:
                local_dir = os.path.join(os.curdir, "models")
                os.makedirs(local_dir, exist_ok=True)
                trainer.save_checkpoint(os.path.join(local_dir, nice_name + ".ckpt"))
                with open(os.path.join(local_dir, nice_name + "_config.yaml"), "w") as f:
                    OmegaConf.save(config, f)

        if not config.model.get("posttrain", False) and config.model.get("lightning_module", None) != "AnnotatedNotesModule":
            if not config.get("no_eval", False): # TODO: Move this elsewhere
                evaluate_model(nice_name + ".ckpt", config, config, data_module, config.debug, model, False)
                if not config.get("no_interpret", True):
                    interpret_model(nice_name + ".ckpt", config, config, data_module, config.debug, model)
        elif config.model.get("train_schedule", None) != "few-shot":
            trainer.test(model, data_module)
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()
