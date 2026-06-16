# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

import pickle
import time
from datetime import datetime
from typing import Any

import lightning as pl
import numpy as np
import polars
import torch
from lightning import LightningModule
from omegaconf import OmegaConf

from torch import nn as nn

from baselines.Muon.muon_adamw import MuonAdamW
from structured.models.utils import to_cuda
from structured.models.baseline_models import *
from structured.models.new_models import *
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LinearLR, ConstantLR, SequentialLR, CosineAnnealingLR
# from baselines.Muon.muon import Muon
import pyarrow as pa


class TokenBudgetCallback(pl.Callback):
    """Stop pretraining once a cumulative token budget has been consumed."""

    def __init__(self, max_tokens: int):
        self.max_tokens = max_tokens
        self.tokens_seen = 0
        self.tokens_sq_seen = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Lightning suffixes the key with _step when on_step=True and on_epoch=True
        token_count = trainer.callback_metrics.get(
            "train/token_count_step",
            trainer.callback_metrics.get("train/token_count", 0),
        )
        self.tokens_seen += float(token_count)
        self.tokens_sq_seen += float(token_count) ** 2
        pl_module.log("train/tokens_seen", self.tokens_seen, on_step=True, on_epoch=False, prog_bar=False, logger=True)
        pl_module.log("train/tokens_sq_seen", self.tokens_sq_seen, on_step=True, on_epoch=False, prog_bar=False, logger=True)
        if self.tokens_seen >= self.max_tokens:
            trainer.should_stop = True


class WrapperPretrainingLightningModule(pl.LightningModule):
    def __init__(self, config: Any):
        super().__init__()
        self.config = config

        self.tokens_table = polars.read_parquet(config.paths.code_count_combined_path)
        # Sort by highest entropy
        self.tokens_table = self.tokens_table.sort("entropy", nulls_last=True, descending=True)
        self.tokens = ["<unk>"] + self.tokens_table.top_k(self.config.model.baseline_vocab_size, by="entropy")["code"].to_list()
        self.token_map = {k: idx for idx, k in enumerate(self.tokens)}
        with open(config.paths.omop_ontology, "rb") as f:
            self.ontology = pickle.load(f)

        self.model = eval(config.model.model_class)(config, token_map=self.token_map, ontology=self.ontology, mode="pretrain", token_table=self.tokens_table)
        self.loss = nn.CrossEntropyLoss()

        if getattr(self.model, "use_freq_norm_loss", False):
            top_k_df = polars.read_parquet(config.paths.top_k_events_path)
            freq_map = {
                row["code"]: row["negative_event_count"] + row["positive_event_count"]
                for row in top_k_df.iter_rows(named=True)
            }
            self.model.token_frequency = torch.tensor(
                [float(freq_map.get(tok, 1)) for tok in self.tokens],
                dtype=torch.float32,
            )

        # Pretraining: nothing should be filtered
        # self.valid_patients_filter = ValidPatientMEDSFilter(config, ontology=self.ontology)
        # self.synonym_filter = SynonymMEDSFilter(config, ontology=self.ontology)
        self.token_filters = []
        self.meds_filters = []
        self.epoch_count = 0

        self.last_batch_idx = defaultdict(lambda: -1)
        self.last_batch = None
        self.last_losses = None
        self.nan_triggered = False

        self.results = defaultdict(list)

    def checkpoint_name(self):
        today = datetime.datetime.now().strftime("%Y-%m-%d")
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = f"{total_params // 1e6}M"
        checkpoint_name = "_".join([
            self.config.model.model_name_nice,
            total_params,
            today
        ])
        nice_name = checkpoint_name.replace("/", "_")
        return nice_name

    def configure_model(self) -> None:
        """When running under FSDP, wrap the trainable model while keeping the
        frozen code encoder fully replicated on each device (not sharded).

        ``wrap()`` is a no-op when there is no active ``enable_wrap`` / FSDP
        context (e.g. single-GPU or DDP), so this is always safe to call.
        """
        if not isinstance(self.model, NewLCMModelForCausalMultitaskPrediction):
            return
        from torch.distributed.fsdp.wrap import wrap
        frozen_encoder = self.model.base_model.code_encoder_decoder_model
        # Wrap the model with FSDP but exclude the frozen encoder.  Its
        # parameters stay fully replicated on every device instead of being
        # sharded, avoiding a costly all-gather of ~600M frozen params every
        # forward pass.
        self.model = wrap(self.model, ignored_states=[frozen_encoder])

    def forward(self, inputs, logits=False):
        outputs = None
        logits = None
        return outputs, logits

    def collate(self, batch, *args, **kwargs):
        # Note: Batch size > 1 does not work with FEMR
        labels = {k: [batch[i]["label"][k] for i in range(len(batch))] for k in batch[0]["label"].keys()}
        # Drop all events before the diagnosis + configured time

        for filter in self.meds_filters:
            batch = filter.filter(batch)
            if batch is None:
                return batch, labels, 0

        col_batch, token_count = self.model.collate(batch)

        if col_batch is None or token_count <= 0:
            return None, labels, 0

        col_batch = to_cuda(col_batch, self.device)
        for k, v in labels.items():
            if v[0] is not None and "value" in k and labels[k] is not None and all(x is not None for x in labels[k]):
                if k == "boolean_value":
                    labels[k] = torch.tensor(labels[k]).long().to(self.device)
                else:
                    labels[k] = torch.tensor(labels[k]).to(self.device)

        # If there are too many measurements, keep the last n
        for filter in self.token_filters:
            col_batch = filter.filter(col_batch)

        return col_batch, labels, token_count

    def step_base(self, batch, batch_idx, stage):
        inputs, labels, token_count = self.collate(batch)
        if inputs is None or token_count <= 0:
            return None

        input_np = {k: (v.cpu().numpy() if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

        # with FlopTensorDispatchMode(self.model) as ftdm:
        t0 = time.perf_counter()
        outputs = self.model.forward(inputs)
        inference_time = time.perf_counter() - t0
        loss = outputs.loss
            # flops_forward = max(ftdm.flop_counts["model"].values()) # Only one value and 0

        self.log(f"{stage}/batch_idx", batch_idx,
                 on_step=True,
                 on_epoch=True,
                 prog_bar=False,
                 logger=True,
                 batch_size=self.config.model.batch_size)


        self.log(f"{stage}/loss", loss,
                 on_step=True,
                 on_epoch=True,
                 prog_bar=True,
                 logger=True,
                 batch_size=self.config.model.batch_size)

        if "other_losses" in dir(outputs):
            for k, v in outputs.other_losses.items():
                self.log(f"{stage}/other_losses/{k}", v,
                         on_step=True,
                         on_epoch=True,
                         prog_bar=self.config.debug,
                         logger=True,
                         batch_size=self.config.model.batch_size)

        # self.log(f"{stage}/flops", flops_forward,
        #          on_step=True,
        #          on_epoch=True,
        #          prog_bar=False,
        #          logger=True,
        #          batch_size=self.config.model.batch_size)

        if token_count is not None:
            self.log(f"{stage}/token_count", token_count,
                     on_step=True,
                     on_epoch=True,
                     prog_bar=False,
                     logger=True,
                     batch_size=self.config.model.batch_size)
            self.log(f"{stage}/seq_len_sq", token_count ** 2,
                     on_step=True,
                     on_epoch=True,
                     prog_bar=False,
                     logger=True,
                     batch_size=self.config.model.batch_size)

        self.log(f"{stage}/inference_time", inference_time,
                 on_step=True,
                 on_epoch=True,
                 prog_bar=False,
                 logger=True,
                 batch_size=self.config.model.batch_size)

        if stage == "test" and self.config.get("eval_inference_time", False):
            self.results["batch_idx"].append(batch_idx)
            self.results["inference_time"].append(inference_time)
            self.results["token_count"].append(token_count)
            _cache = getattr(getattr(self.model, "base_model", None), "code_embedding_lookup", None)
            self.results["seen_codes"].append(len(_cache) if _cache is not None else 0)

        return loss

    def save_inference_results(self) -> None:
        if not self.results:
            return
        save_path = os.path.join(self.config.paths.results_new, self.config.sql.name)
        os.makedirs(save_path, exist_ok=True)
        nice_mname = self.checkpoint_name().replace("/", "_")
        full_save_path = os.path.join(save_path, f"{nice_mname}_inference_results.parquet")
        pyarrow_table = pa.Table.from_pydict(dict(self.results))
        pq.write_table(pyarrow_table, full_save_path)
        print(f"Saved inference timing results to {full_save_path}")

    def on_test_end(self) -> None:
        if self.config.get("eval_inference_time", False):
            self.save_inference_results()

    def training_step(self, batch, batch_idx):
        return self.step_base(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        return self.step_base(batch, batch_idx, "val")

    def test_step(self, batch, batch_idx):
        return self.step_base(batch, batch_idx, "test")

    def predict_step(self, *args: Any, last_hidden_state=True, **kwargs: Any):
        pass

    def configure_optimizers(self):
        if "Muon" in self.config.model.optimizer.name:
            optimizer = MuonAdamW(
                self.parameters(),
                muon_lr=self.config.model.optimizer.lr_muon,
                adamw_lr=self.config.model.optimizer.lr,
                adamw_weight_decay=self.config.model.optimizer.weight_decay,
                muon_weight_decay=self.config.model.optimizer.weight_decay_muon,
                betas=self.config.model.optimizer.betas
            )
        else:
            optimizer = eval(self.config.model.optimizer.name)(
                self.parameters(),
                lr=self.config.model.optimizer.lr,
                weight_decay=self.config.model.optimizer.weight_decay,
                betas=self.config.model.optimizer.betas,
            )

        scheduler_config = self.config.model.optimizer.get("scheduler", None)
        if scheduler_config is None:
            return optimizer

        if scheduler_config.name == "wsd":
            warmup_steps = scheduler_config.warmup_steps
            stable_steps = scheduler_config.stable_steps
            decay_steps = scheduler_config.decay_steps
            min_lr_ratio = scheduler_config.get("min_lr_ratio", 0.0)
            decay_type = scheduler_config.get("decay_type", "linear")

            warmup_scheduler = LinearLR(
                optimizer,
                start_factor=1e-8,
                end_factor=1.0,
                total_iters=warmup_steps
            )
            stable_scheduler = ConstantLR(
                optimizer,
                factor=1.0,
                total_iters=stable_steps
            )
            if decay_type == "cosine":
                decay_scheduler = CosineAnnealingLR(
                    optimizer,
                    T_max=decay_steps,
                    eta_min=self.config.model.optimizer.lr * min_lr_ratio
                )
            else:
                decay_scheduler = LinearLR(
                    optimizer,
                    start_factor=1.0,
                    end_factor=min_lr_ratio,
                    total_iters=decay_steps
                )

            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, stable_scheduler, decay_scheduler],
                milestones=[warmup_steps, warmup_steps + stable_steps]
            )

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step",
                    "frequency": 1
                }
            }

        return optimizer

class WrapperPosttrainingLightningModule(pl.LightningModule):
    def __init__(self, config: DictConfig):
        super().__init__()
        self.config = config
        # Load checkpoint
        checkpoints_path = config.paths.checkpoints
        if "/" in config.base_checkpoint and not config.get("cross_eval", False):
            checkpoints_path = os.path.sep.join(checkpoints_path.split(os.path.sep)[:-1])
        base_checkpoint_path = os.path.join(checkpoints_path, config.base_checkpoint)
        self.base_checkpoint_name = config.base_checkpoint

        if os.path.exists(base_checkpoint_path.replace(".ckpt", "_config.yaml")):
            with open(base_checkpoint_path.replace(".ckpt", "_config.yaml"), "r") as f:
                checkpoint_config = OmegaConf.load(f)

            checkpoint_config.paths = config.paths
        else:
            checkpoint_config = config
            # TODO: Make this raise an error
        self.base_wrapper = WrapperPretrainingLightningModule.load_from_checkpoint(base_checkpoint_path, config=checkpoint_config, weights_only=False)

        # Freeze if doing few-shot learning
        if self.config.model.get("frozen", False):
            for param in self.base_wrapper.model.parameters():
                param.requires_grad = False

        # Linear head
        self.final_hidden_size = self.base_wrapper.model.final_hidden_size
        labels = config.model.get("labels", "default")
        if labels == "default": # The ones in our DCM dataset.
            self.num_classes = [2]
            self.num_tasks = 1
            self.task_names = ["clf"]
            self.class_to_idx = {"clf": 0}
        elif labels == "ehrshot":
            self.task_names = list(config.model.label_types.keys())
            self.num_tasks = len(self.task_names)
            self.num_classes = [config.model.label_types[k]["count"] for k in config.model.label_types]
            self.class_to_idx = {k: i for i, k in enumerate(self.task_names)}
        elif labels == "mimic":
            task_name = config.model.task
            self.task_names = [task_name]
            self.num_tasks = 1
            self.num_classes = [2]
            self.class_to_idx = {task_name: 0}

        self.linear_heads = []
        for tn, n_classes in zip(self.task_names, self.num_classes):
            if tn == "chexpert":
                self.linear_heads.append(nn.Linear(self.final_hidden_size, n_classes * 2))  # CheXpert has 14 multi-label classes
            else:
                self.linear_heads.append(nn.Linear(self.final_hidden_size, n_classes))
        self.linear_heads = nn.ModuleList(self.linear_heads)

        self.results = defaultdict(list)
        self.loss = nn.CrossEntropyLoss()
        self.train_schedule = self.config.model.get("train_schedule", "ft-only")
        self.epoch_count = -1
        if self.train_schedule == "few-shot":
            self.k_schedule = config.model.shots.power ** np.arange(config.model.shots.start, int(np.log(config.model.shots.stop) / np.log(config.model.shots.power) + 1))
            self.seen_batch_ids = defaultdict(lambda: set())

        self.results = defaultdict(list)

        self.label_type = config.model.get("labels", "default")
        self.sample_ratio = None
        if self.label_type == "default":
            slt_cfg = config.sql.simplified_label_table
            slt_df = polars.read_parquet(config.sql.simplified_label_table_path).filter(
                polars.col(slt_cfg.prediction_date).is_not_null()
            )
            self.class_ratio_base = np.array([
                (slt_df[slt_cfg.label] == False).sum(),
                (slt_df[slt_cfg.label] == True).sum(),
            ])

            if config.model.get("name") == "dcm-base-paper":
                self.valid_patients_filter = ValidPatientMEDSFilter(config)
            else:
                self.valid_patients_filter = ValidPatientSimplifiedFilter(config)
            self.synonym_filter = SynonymMEDSFilter(config, ontology=self.base_wrapper.ontology)

            self.class_count = {"clf": [0, 0]}
            self.class_ratio = self.class_ratio_base / self.class_ratio_base.min()
            self.sample_ratio = self.config.model.get("sample_ratio", None)
            self.class_sample_weight = self.class_ratio.copy()
            # Replace the maximal class with the max_sample
            if self.sample_ratio is not None:
                self.class_sample_weight[np.argmax(self.class_sample_weight)] = self.sample_ratio
            self.class_sample_weight = 1 / self.class_sample_weight
            self.loss.weight = torch.tensor(self.class_sample_weight).float().to(self.device)

            self.base_wrapper.meds_filters = [
                self.valid_patients_filter,
                self.synonym_filter
            ]
        elif self.label_type == "ehrshot" or self.label_type == "mimic":
            self.simple_prediction_time_filter = SimplePredictionTimeFilter(config)
            self.class_count = {k: [0, 0] for k in self.task_names}
            self.class_sample_weight = np.array([1, 1])

            self.base_wrapper.meds_filters = [
                self.simple_prediction_time_filter
            ]
            # self.validation_seen = {k: 0 for k in self.task_names}
            # self.max_validation = config.model.get("max_validation", 1000) # Per task
        if self.config.model.get("include_notes_concepts", None):
            self.base_wrapper.model.base_model.utilize_notes = self.config.model.get("include_notes_concepts")
            # self.base_wrapper.model.base_model.target_embedding_str = ", ".join(config.model.lm.terms)
        if self.config.get("eval_representations", False):
            self.base_wrapper.model.eval_representations = True

    def ensure_cuda(self):
        self.to("cuda")
        self.model = self.base_wrapper.model.to("cuda")
        pass

    def checkpoint_name(self):
        postfix = f"_{self.config.model.name}"
        if self.config.model.name == "dcm-base-paper":
            postfix = f"_{self.config.horizon.upper.days}" + postfix
        if self.config.cross_eval:
            postfix = postfix + f"_cross_eval"
        if self.config.get("eval_representations", False):
            postfix = postfix + f"_eval_representations"
        if self.config.get("zero_shot_notes", False):
            postfix = postfix + f"_zero_shot_notes_{self.config.zero_shot_notes}"
        if self.config.model.get("include_notes_concepts", None):
            postfix = postfix + f"_notes_concepts"
        if self.config.model.name == "mimic-iv":
            postfix = postfix + f"_{self.config.model.task}"
        new_checkpoint_name = self.base_checkpoint_name.replace(".ckpt", f"{postfix}")
        if self.config.model.name == "mimic-iv":
            new_checkpoint_name = new_checkpoint_name.replace("/", "_")
        return new_checkpoint_name

    def on_train_epoch_start(self):
        self.epoch_count += 1
        # Reset per-epoch class counts so each phase starts with fresh 1:1 sampling.
        if self.train_schedule == "posttrain_ft":
            self.class_count = {k: [0, 0] for k in self.task_names}

    def on_train_batch_start(self, batch, batch_idx):
        if self.train_schedule == "few-shot":
            if self.epoch_count == len(self.k_schedule):
                return -1
            if np.all([np.sum(cc) for cc in self.class_count.values()] == 2 * self.k_schedule[self.epoch_count]):
                return -1
        return None

    def on_train_epoch_end(self):
        if self.train_schedule == "few-shot":
            print(f"Epoch {self.epoch_count}: ({self.class_count}) examples seen.")
            self.trainer.validate_loop.run()

    def on_validation_start(self) -> None:
        if self.label_type in ("ehrshot", "mimic"):
            self.validation_seen = {k: 0 for k in self.task_names}

    def step_base(self, batch, batch_idx, stage):
        if self.label_type == "ehrshot":
            current_task = batch[0]["task"]
            current_idx = self.class_to_idx[current_task]
            if "lab" in batch[0]["task"]:
                true_label = "integer_value"
                boolean_label = batch[0]["label"]["integer_value"] != 0
            elif batch[0]["task"] == "chexpert":
                batch[0]["label"]["integer_value"] = sum([int(x) for x in bin(batch[0]["label"]["integer_value"])[2:].zfill(14)])
                true_label = "integer_value"
                boolean_label = batch[0]["label"]["integer_value"] != 0
            else:
                true_label = "boolean_value"
                boolean_label = batch[0]["label"]["boolean_value"]
        elif self.label_type == "default":
            current_task = self.task_names[0]
            current_idx = 0
            boolean_label = batch[0]["label"]["boolean_value"]
            true_label = "boolean_value"
        elif self.label_type == "mimic":
            current_task = self.task_names[0]
            current_idx = 0
            true_label = "boolean_value"
            boolean_label = batch[0]["label"]["boolean_value"]

        if stage == "train":
            # if self.label_type == "mimic":
            #     counts = self.class_count[current_task]
            #     if counts[0] != counts[1] and int(boolean_label) == np.argmax(counts):
            #         return None
            if self.train_schedule == "few-shot" and self.label_type != "ehrshot":
                if boolean_label is None:
                    return None
                if int(boolean_label) == np.argmax(self.class_count[current_task]):
                    return None
                if batch_idx in self.seen_batch_ids[current_task]: # Skip to most recent batch to avoid overlap
                    return None
                if np.sum(self.class_count[current_task]) == 2 * self.k_schedule[self.epoch_count]:
                    return None
            elif self.label_type == "ehrshot":
                if int(boolean_label) == np.argmax(self.class_count[current_task]) and self.class_count[current_task][0] != self.class_count[current_task][1]:
                    return None
                if batch_idx in self.seen_batch_ids[current_task]:
                    return None
                if np.sum(self.class_count[current_task]) == 2 * self.k_schedule[self.epoch_count]:
                    return None
            elif self.train_schedule in ("ft-only", "full-ft") and self.sample_ratio is not None:
                if boolean_label is None:
                    return None
                if int(boolean_label) == np.argmax(self.class_count[current_task]):
                    return None

        inputs, labels, token_count = self.base_wrapper.collate(batch)

        if inputs is None or token_count == 0 or labels[true_label][0] is None:
            return None

        if not self.config.get("debug_loop", False):
            # Forward pass base model
            t0 = time.perf_counter()
            outputs = self.base_wrapper.model(inputs)
            inference_time = time.perf_counter() - t0

            # posttrain_ft phase 1 (epoch 0): further pretrain on balanced cohort+controls
            if self.train_schedule == "full-ft" and self.epoch_count == 0:
                loss = outputs.loss
                if loss is None:
                    return None
                if loss.dim() == 0:
                    loss = loss.unsqueeze(0)
                self.log(f"{stage}/loss/{current_task}_pretrain", loss.mean(),
                         on_step=True, on_epoch=True, prog_bar=True, logger=True,
                         batch_size=self.config.model.batch_size)
                if hasattr(outputs, "other_losses") and outputs.other_losses is not None:
                    for k, v in outputs.other_losses.items():
                        self.log(f"{stage}/other_losses/{k}", v,
                                 on_step=True, on_epoch=True, prog_bar=False, logger=True,
                                 batch_size=self.config.model.batch_size)
                self.log(f"{stage}/inference_time", inference_time,
                         on_step=True, on_epoch=True, prog_bar=False, logger=True,
                         batch_size=self.config.model.batch_size)
                self.log(f"{stage}/class_count",
                         self.class_count[current_task][1] / max(self.class_count[current_task][0], 1),
                         on_step=True, on_epoch=True, prog_bar=False, logger=True,
                         batch_size=self.config.model.batch_size)
                if stage == "train":
                    self.class_count[current_task][int(boolean_label)] += (
                        1 * self.class_sample_weight[int(boolean_label)]
                    )
                return loss.mean()
        else:
            outputs = WrapperOutputs(final_hidden_state=torch.zeros((1, 128, self.final_hidden_size)).to(self.device))
            labels = {true_label: torch.tensor([batch[0]["label"][true_label]]).long().to(self.device)}
        if "final_hidden_state" in outputs:
            final_hidden_state = outputs.final_hidden_state
        elif "last_hidden_state" in outputs:
            final_hidden_state = outputs.last_hidden_state
        else:
            final_hidden_state = outputs.logits

        if final_hidden_state.size(0) == 0:
            return None


        if final_hidden_state.dim() == 2:
            try:
                classifier_outputs = self.linear_heads[current_idx](final_hidden_state[-1, :]).unsqueeze(0)
            except IndexError:
                return None
        elif final_hidden_state.dim() == 3:
            try:
                classifier_outputs = self.linear_heads[current_idx](final_hidden_state[..., -1, :])
            except IndexError:
                return None

        # If the task is chexpert, reshape
        if current_task == "chexpert":
            classifier_outputs = classifier_outputs.view(1, -1, 14)
            label_ = torch.tensor([int(x) for x in bin(batch[0]["label"]["integer_value"])[2:].zfill(14)]).to(classifier_outputs.device)
            loss = self.loss(classifier_outputs.view(-1, 2), label_)
        else:
            loss = self.loss(classifier_outputs, labels[true_label])

        if stage == "train" and self.train_schedule == "few-shot":
            self.seen_batch_ids[current_task].add(batch_idx)

        if loss.dim() == 0:
            loss = loss.unsqueeze(0)

        if not self.config.get("debug_loop", False):
            self.log(f"{stage}/inference_time", inference_time,
                     on_step=True,
                     on_epoch=True,
                     prog_bar=False,
                     logger=True,
                     batch_size=self.config.model.batch_size)

        self.log(f"{stage}/batch_idx", batch_idx,
                 on_step=True,
                 on_epoch=True,
                 prog_bar=False,
                 logger=True,
                 batch_size=self.config.model.batch_size)

        self.log(f"{stage}/class_count", self.class_count[current_task][1] / max(self.class_count[current_task][0], 1),
                 on_step=True,
                 on_epoch=True,
                 prog_bar=False,
                 logger=True,
                 batch_size=self.config.model.batch_size)

        for i, l in enumerate(loss):
            self.log(f"{stage}/loss/{current_task}", l,
                     on_step=True,
                     on_epoch=True,
                     prog_bar=True,
                     logger=True,
                     batch_size=self.config.model.batch_size)

        if stage == "train":
            new_class_count = self.class_count[current_task][int(boolean_label)]
            new_class_count = new_class_count + 1 * self.class_sample_weight[int(boolean_label)] # Prevent Numpy from broadcasting
            self.class_count[current_task][int(boolean_label)] = new_class_count

        final_loss = torch.sum(loss)
        if self.config.get("debug_loop", False):
            print(f"Epoch {self.epoch_count}: ({self.class_count}) examples seen.")
            return final_loss

        if stage == "test" and self.train_schedule != "few-shot":
            self.results["loss"].append([l.item() for l in loss])
            self.results["labels"].append([(l.tolist() if isinstance(l, torch.Tensor) else l) for l in labels[true_label]])
            self.results["id"].append([batch["label"]["subject_id"] for batch in batch])
            self.results["current_task"].append([current_task])
            self.results["inference_time"].append([inference_time])
            _m = self.base_wrapper.model
            _cache = getattr(getattr(_m, "base_model", None), "code_embedding_lookup", None)
            self.results["seen_codes"].append([len(_cache) if _cache is not None else 0])
            if self.config.get("eval_representations", False):
                self.results["representation"].append(final_hidden_state[..., -1, :].squeeze().cpu().numpy())
                if outputs.encoder_embeddings is not None:
                    code_order = torch.stack(inputs["code_order"])        # (batch, seq)
                    valid_mask = (code_order != 0)                        # exclude padding
                    note_mask  = outputs.is_note_mask & valid_mask.cpu()
                    code_mask  = ~outputs.is_note_mask & valid_mask.cpu()
                    enc = outputs.encoder_embeddings                      # (batch, seq, d)
                    # Always append (even if empty) to stay index-aligned with results["labels"].
                    self.results["encoder_embeddings_code"].append(enc[code_mask].numpy())
                    self.results["encoder_embeddings_note"].append(enc[note_mask].numpy())
            for idx, logit_i in enumerate(classifier_outputs.T):
                self.results[f"{current_task}_logit_{idx}"].append(logit_i.cpu().item())

        if stage == "val" and self.train_schedule == "few-shot":
            self.results["epoch_count"].append([self.epoch_count for l in loss])
            self.results["loss"].append([l.item() for l in loss])
            self.results["labels"].append([(l.flatten().tolist() if isinstance(l, torch.Tensor) else l) for l in labels[true_label]])
            self.results["id"].append([batch["label"]["subject_id"] for batch in batch])
            self.results["current_task"].append([self.class_to_idx[current_task]])
            if self.label_type == "ehrshot":
                if current_task == "chexpert":
                    self.results["logits"].append(classifier_outputs.flatten().cpu().tolist()) # (batch, logit, task)
                else:
                    self.results["logits"].append(classifier_outputs.squeeze().cpu().tolist())
            else:
                for idx, logit_i in enumerate(classifier_outputs.T):
                    self.results[f"clf_logit_{idx}"].append(logit_i.cpu().item())
            

        return final_loss

    def save_results(self) -> None:
        posttrain_wandb_id = None
        if self.trainer is not None and self.trainer.logger is not None:
            try:
                posttrain_wandb_id = self.trainer.logger.experiment.id
            except Exception:
                pass

        default_save = self.config.model.get("default_save", False)
        if default_save:
            metadata = {
                "model": str(self.base_wrapper.checkpoint_name()),
                "checkpoint": str(self.config.base_checkpoint),
                "task": "binary",
                "config": str(self.config),
            }
        else:
            metadata = {
                "model_name": str(self.base_wrapper.checkpoint_name()),
                "task": "multiple_binary",
                "checkpoint": str(self.config.base_checkpoint),
                "num_tasks": str(self.num_tasks),
                "task_names": str(self.task_names),
                "num_classes": str(self.num_classes),
                "pretrain_wandb_id": str(self.base_wrapper.config.get("wandb_id", None)),
                "wandb_id": str(posttrain_wandb_id),
                "config": str(self.config),
            }
        # Embedding arrays can't go into Parquet — save separately and drop from table.
        embedding_keys = [k for k in self.results if k.startswith("encoder_embeddings_")]
        if embedding_keys:
            # results["labels"] is [[lbl, ...], ...] — flatten to one label per batch step.
            flat_labels = [
                int(l[0]) if isinstance(l, (list, torch.Tensor)) else int(l)
                for batch_lbls in self.results["labels"]
                for l in batch_lbls
            ]
            for emb_key in ("encoder_embeddings_code", "encoder_embeddings_note"):
                if emb_key not in self.results:
                    continue
                token_labels = np.concatenate([
                    np.full(arr.shape[0], lbl, dtype=np.int8)
                    for arr, lbl in zip(self.results[emb_key], flat_labels)
                ])
                self.results[f"{emb_key}_labels"] = [token_labels]
                embedding_keys.append(f"{emb_key}_labels")
        embedding_arrays = {k: np.concatenate(self.results.pop(k), axis=0) for k in embedding_keys}

        pyarrow_table = pa.Table.from_pydict(self.results, metadata=metadata)
        checkpoint_name = self.checkpoint_name()
        nice_mname = checkpoint_name.replace("/", "_")
        if self.config.debug:
            return
        save_path = self.config.paths.results if default_save else os.path.join(self.config.paths.results_new, self.config.sql.name)
        full_save_path = os.path.join(save_path, f"{nice_mname}_results.parquet")
        pq.write_table(pyarrow_table, full_save_path)
        with open(full_save_path, "rb") as f:
            os.fsync(f.fileno())
        print(f"Saved to {full_save_path}")
        for emb_key, emb_arr in embedding_arrays.items():
            emb_path = os.path.join(save_path, f"{nice_mname}_{emb_key}.npy")
            np.save(emb_path, emb_arr)
            print(f"Saved {emb_key} embeddings ({emb_arr.shape}) to {emb_path}")
        print(f"Exists? {os.path.exists(full_save_path)}")
        # fsync to disk
        time.sleep(15)
        pass

    def on_train_end(self) -> None:
        if self.train_schedule == "few-shot":
            self.save_results()
        
    def on_test_end(self) -> None:
        if self.train_schedule != "few-shot":
            self.save_results()

    def training_step(self, batch, batch_idx):
        return self.step_base(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        return self.step_base(batch, batch_idx, "val")

    def test_step(self, batch, batch_idx):
        return self.step_base(batch, batch_idx, "test")

    def predict_step(self, batch, last_hidden_state=True, **kwargs: Any):
        # if self.linear_heads[0].weight.device.type != "cuda":
        #     self.linear_heads = nn.ModuleList[head.to("cuda") for head in self.linear_heads]

        if self.label_type == "ehrshot":
            current_task = batch[0]["task"]
            current_idx = self.class_to_idx[current_task]
            if "lab" in batch[0]["task"]:
                true_label = "integer_value"
                boolean_label = batch[0]["label"]["integer_value"] == 3
            elif batch[0]["task"] == "chexpert":
                batch[0]["label"]["integer_value"] = sum([int(x) for x in bin(batch[0]["label"]["integer_value"])[2:].zfill(14)])
                true_label = "integer_value"
                boolean_label = batch[0]["label"]["integer_value"] != 0
            else:
                true_label = "boolean_value"
                boolean_label = batch[0]["label"]["boolean_value"]
        elif self.label_type == "default":
            current_task = self.task_names[0]
            current_idx = 0
            boolean_label = batch[0]["label"]["boolean_value"]
            true_label = "boolean_value"
        elif self.label_type == "mimic":
            current_task = self.task_names[0]
            current_idx = 0
            boolean_label = batch[0]["label"]["boolean_value"]
            true_label = "boolean_value"

        inputs, labels, _ = self.base_wrapper.collate(batch)

        if inputs is None:
            return None

        # Forward pass base model
        outputs = self.base_wrapper.model(inputs)
        if "final_hidden_state" in outputs:
            final_hidden_state = outputs.final_hidden_state
        elif "last_hidden_state" in outputs:
            final_hidden_state = outputs.last_hidden_state
        else:
            final_hidden_state = outputs.logits

        if final_hidden_state.size(0) == 0:
            return None

        if final_hidden_state.dim() == 2:
            try:
                classifier_outputs = self.linear_heads[current_idx](final_hidden_state[-1, :]).unsqueeze(0)
            except IndexError:
                return None
        elif final_hidden_state.dim() == 3:
            try:
                classifier_outputs = self.linear_heads[current_idx](final_hidden_state[..., -1, :])
            except IndexError:
                return None

        # If the task is chexpert, reshape
        if current_task == "chexpert":
            classifier_outputs = classifier_outputs.view(1, -1, 14)
        return {"logits": classifier_outputs, "representations": final_hidden_state}

    def configure_optimizers(self):
        kwargs = {}
        if "Muon" not in self.config.model.optimizer.name:
            kwargs["betas"] = self.config.model.optimizer.betas
        return eval(self.config.model.optimizer.name)(
            self.parameters(),
            lr=self.config.model.optimizer.lr,
            weight_decay=self.config.model.optimizer.weight_decay,
            **kwargs
        )