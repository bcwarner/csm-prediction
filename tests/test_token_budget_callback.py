"""Verify that validation fires after TokenBudgetCallback stops training early.

Exercises the Lightning FitLoop path where:
  _should_check_val_fx() returns True because should_stop=True and _can_stop_early=True
"""
import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import DataLoader, TensorDataset

from structured.models.wrapper_module import TokenBudgetCallback


class _MinimalModule(pl.LightningModule):
    """Tiny stub: logs a fixed token count each training step."""

    def __init__(self, tokens_per_batch: int):
        super().__init__()
        self.layer = nn.Linear(1, 1)
        self.tokens_per_batch = tokens_per_batch
        self.val_step_count = 0

    def training_step(self, batch, batch_idx):
        loss = self.layer(batch[0]).sum()
        # Mirror what WrapperPretrainingLightningModule logs (on_step+on_epoch → _step suffix)
        self.log("train/token_count", float(self.tokens_per_batch),
                 on_step=True, on_epoch=True, prog_bar=False)
        return loss

    def validation_step(self, batch, batch_idx):
        self.val_step_count += 1

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def _make_loader(n: int) -> DataLoader:
    return DataLoader(TensorDataset(torch.ones(n, 1)), batch_size=1)


def test_validation_fires_after_token_budget():
    """Validation should run even when the token budget fires mid-epoch."""
    tokens_per_batch = 100
    n_train = 20
    # Budget triggers after batch 4 (400 >= 350), well before epoch end
    max_tokens = 350

    model = _MinimalModule(tokens_per_batch=tokens_per_batch)
    callback = TokenBudgetCallback(max_tokens=max_tokens)

    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        callbacks=[callback],
        limit_val_batches=1.0,
        enable_checkpointing=False,
        logger=False,
        enable_progress_bar=False,
    )
    trainer.fit(model, train_dataloaders=_make_loader(n_train), val_dataloaders=_make_loader(5))

    # Sanity: budget was actually hit mid-epoch, not at epoch end
    assert callback.tokens_seen < n_train * tokens_per_batch, (
        f"Token budget should have fired before epoch end "
        f"(tokens_seen={callback.tokens_seen}, epoch_total={n_train * tokens_per_batch})"
    )
    assert model.val_step_count > 0, (
        "Validation should have fired after token budget stopped training early"
    )


def test_validation_not_skipped_when_budget_hits_last_batch():
    """Edge case: budget triggered on the very last batch should still validate."""
    tokens_per_batch = 100
    n_train = 5
    max_tokens = n_train * tokens_per_batch  # hits exactly on final batch

    model = _MinimalModule(tokens_per_batch=tokens_per_batch)
    callback = TokenBudgetCallback(max_tokens=max_tokens)

    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        callbacks=[callback],
        limit_val_batches=1.0,
        enable_checkpointing=False,
        logger=False,
        enable_progress_bar=False,
    )
    trainer.fit(model, train_dataloaders=_make_loader(n_train), val_dataloaders=_make_loader(3))

    assert model.val_step_count > 0, "Validation should fire even when budget hits on the last batch"
