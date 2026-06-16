# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

import datetime
import signal

import lightning as pl
import rootutils
from lightning.pytorch.strategies import FSDPStrategy

rootutils.setup_root(__file__, pythonpath=True)

import wandb

import hydra
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint, RichProgressBar, TQDMProgressBar, EarlyStopping
import os
import torch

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
import warnings
import faulthandler
import traceback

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
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"CUDA device name: {torch.cuda.get_device_name()}")
    print(f"CUDA device count: {torch.cuda.device_count()}")
    print(f"CUDA device capability: {torch.cuda.get_device_capability()}")
    print(f"CUDA device ID: {torch.cuda.current_device()}")
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    checkpoints_path = config.paths.checkpoints
    base_sql_name = config.sql.name
    if "/" in config.checkpoint:
        checkpoints_path = "/".join(config.paths.checkpoints.split("/")[:-1])
        base_sql_name = config.checkpoint.split("/")[0]

    checkpoint_path = os.path.join(checkpoints_path, config.checkpoint)
    if os.path.exists(checkpoint_path.replace(".ckpt", "_config.yaml")):
        with open(checkpoint_path.replace(".ckpt", "_config.yaml"), "r") as f:
            checkpoint_config = OmegaConf.load(f)
    else:
        checkpoint_config = config
    # checkpoint_config.paths = config.paths

    limit_test_batches = config.model.limit_test_batches

    checkpoint_config.paths.root = config.paths.root
    dm_checkpoint_config = checkpoint_config.copy()
    dm_checkpoint_config.paths = config.paths

    if config.get("cross_eval", False):
        checkpoint_config.cross_eval = True
        checkpoint_config.sql.simplified_label_table_path = str(config.sql.simplified_label_table_path)
        checkpoint_config.sql.simplified_label_table = config.sql.simplified_label_table
        checkpoint_config.notes = f"{base_sql_name}->{config.sql.name}" + (f";{config.get('notes', '')}" if config.get('notes', None) is not None else "")
        dm_checkpoint_config.sql = config.sql

    if config.get("eval_representations", False):
        checkpoint_config.eval_representations = True

    if config.get("zero_shot_notes", None):
        checkpoint_config.zero_shot_notes = config.zero_shot_notes
        checkpoint_config.notes = f"notes_{config.zero_shot_notes}" + (
            f";{checkpoint_config.get('notes', '')}" if checkpoint_config.get('notes', None) is not None else "")

    data_module = eval(dm_checkpoint_config.model.data_module)(dm_checkpoint_config)
    if isinstance(data_module, MEDSDataModule):
        data_module.prepare_data()
    lm = eval(checkpoint_config.model.lightning_module)

    save_checkpoint = config.model.get("checkpoint", True)
    progress_bar = TQDMProgressBar()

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
        limit_test_batches=limit_test_batches,
        accelerator=config.accelerator if "accelerator" in config else "auto",
        precision=config.model.precision if "precision" in config.model else "32-true",
        strategy=strategy,
        callbacks=[progress_bar],
        #detect_anomaly=True, Doesn't work?
        gradient_clip_val=config.model.gradient_clip_val if "gradient_clip_val" in config.model else None,
    )



    model = lm.load_from_checkpoint(checkpoint_path, config=checkpoint_config, load_base=False, weights_only=False)
    model.ensure_cuda()
    nice_name = model.checkpoint_name()

    if config.get("zero_shot_notes", None):
        model.base_wrapper.model.base_model.utilize_notes = config.zero_shot_notes
        model.base_wrapper.model.base_model.target_embedding_str = ", ".join(config.model.lm.terms)

    # Whenever notes are active in inference, automatically enable embedding-type tracking
    # so that code vs note embeddings are saved separately via is_note_mask.
    _uses_notes = config.get("zero_shot_notes", None) or config.model.get("include_notes_concepts", None)
    if _uses_notes and hasattr(model, "base_wrapper"):
        model.base_wrapper.model.eval_representations = True

    trainer.test(model, data_module)


if __name__ == "__main__":
    main()
