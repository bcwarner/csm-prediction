# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

import datetime

import lightning as pl
import rootutils

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

import wandb

import hydra
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
import os
import torch
import torch._dynamo
torch._dynamo.config.suppress_errors = True

from structured.models.femr_models import *
from structured.models.nlp_models import *
from structured.models.pyhealth_models import *
from structured.models.other_models import *
from structured.models.combined_models import *


from structured.data import MEDSDataModule, AbstractsDataModule
from structured.evaluate import evaluate_model
from structured.interpret import interpret_model

@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig):
    # Set seed
    pl.seed_everything(config.seed)

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Turn on Ampere stuff
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_module = AbstractsDataModule(config)
    data_module.prepare_data()
    lm = HFPretrainingModule(config)

    today = datetime.datetime.now().strftime("%Y-%m-%d")
    checkpoint_name = "_".join(config.pretraining_model.split("/"))
    nice_name = f"abstracts_{checkpoint_name}_{today}".replace("/", "_")

    if not config.debug:
        logger = WandbLogger(
            checkpoint_name=nice_name,
            project=config.logging.project,
            name=nice_name,
        )
        config.wandb_run = logger.experiment.id
    else:
        logger = None

    checkpoint_callback = ModelCheckpoint(
        save_on_train_epoch_end=not config.debug and not config.profile,
    )
    early_stopping_callback = EarlyStopping(
        monitor="val/loss",
        patience=config.train.early_stopping.patience,
        mode="min",
        verbose=True,
    )

    trainer = pl.Trainer(
        max_epochs=10 if not config.debug else 1, # Different from config
        logger=logger,
        accumulate_grad_batches=config.train.accumulate_grad_batches,
        accelerator=config.accelerator if "accelerator" in config else "auto",
        precision=config.model.precision if "precision" in config.model else "32-true",
        callbacks=[checkpoint_callback, early_stopping_callback],
        check_val_every_n_epoch=1000 if config.debug else 1,
        fast_dev_run=config.debug,
    )

    trainer.fit(lm, data_module)
    if not os.path.exists(os.path.join(os.curdir, "models")):
        os.makedirs("models")
    lm.model.save_pretrained(os.path.join(os.curdir, "models", nice_name))

if __name__ == "__main__":
    main()
