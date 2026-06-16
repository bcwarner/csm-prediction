# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

import os
import pickle
import shelve
import random
import time
from collections import defaultdict
from typing import Any, Union, Callable, Tuple, Optional, Dict

import lightning as pl
import numpy as np
import polars

import torch.nn as nn
import torch
import torchmetrics
import tqdm
import wtpsplit
from peft import LoraConfig, get_peft_model
from requests.auth import HTTPBasicAuth
from sentence_transformers import util
from torch.nn import MultiheadAttention, TransformerDecoderLayer
from torch.nn import ModuleList
from torch.nn.modules.module import T
from torch.utils.hooks import RemovableHandle
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM, GenerationMixin, BatchEncoding, \
    BitsAndBytesConfig
import pyarrow.parquet as pq
import pyarrow as pa
import meds

from Sophia.sophia import SophiaG
from torch.optim.lr_scheduler import LinearLR
from structured.filters import RightCensorTokensFEMRFilter, ValidPatientMEDSFilter, SynonymMEDSFilter
from structured.models.femr_models import FEMRLightningModule
from structured.models.nlp_models import HFPretrainingModule

# MEDS 0.4.0 birth/death codes
BIRTH_CODE = meds.birth_code  # "MEDS_BIRTH"
DEATH_CODE = meds.death_code  # "MEDS_DEATH"
LEGACY_BIRTH_CODE = "SNOMED/184099003"
LEGACY_DEATH_CODE = "SNOMED/419620001"

class ContentFilteredError(Exception):
    """Raised when the API rejects a request due to content policy.

    Unlike rate-limit or server errors, content filter hits are deterministic —
    retrying the same input always produces the same result — so callers should
    skip the patient rather than retry.
    """


class OpenAITokenizerWrapper():
    def __init__(self, config):
        import tiktoken
        self.config = config
        self.tokenizer = tiktoken.encoding_for_model(config.model.lm.base_tokenizer)

    def __call__(self, text, **kwargs):
        values = self.tokenizer.encode(text)
        return BatchEncoding({"input_ids": torch.tensor(values).unsqueeze(0)})

class NotesConcatLightningModule(FEMRLightningModule):
    def __init__(self, config: Any):
        config_copy = config.copy()
        config_copy.model = config.model.ehr
        super().__init__(config_copy)

        self.config = config
        # Disable hf tokenizer parallelization
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        self.zero_shot = config.get("zero_shot", False)

        bnb_config = config.model.lm.get("bnb_config", None)
        if bnb_config is not None:
            bnb_config = BitsAndBytesConfig(**bnb_config)
        if config.model.lm.get("clf_head", "linear") == "linear" and not self.zero_shot:
            self.hf_model = AutoModel.from_pretrained(config.model.lm.pretrained_model_name, quantization_config=bnb_config, torch_dtype=torch.bfloat16)
        elif config.model.lm.clf_head == "it" or self.zero_shot:
            self.hf_model = AutoModelForCausalLM.from_pretrained(config.model.lm.pretrained_model_name, quantization_config=bnb_config)
        else:
            self.hf_model = None
        freeze_layers = None if config.model.lm.freeze is True else config.model.lm.freeze
        if freeze_layers is None:
            # Freeze everything, including non-transformer layers.
            for param in self.hf_model.parameters():
                param.requires_grad = False
        elif freeze_layers == False:
            pass # Do not freeze anything
        else:
            # Freeze all but the last transformer layer.
            unseen_children = list(self.hf_model.named_children())
            transformer_layers = None
            while len(unseen_children) > 0:
                name, module = unseen_children.pop(0)
                if isinstance(module, ModuleList):
                    transformer_layers = module
                    break
                unseen_children.extend(list(module.named_children()))

            for param in transformer_layers[slice(freeze_layers)].parameters():
                param.requires_grad = False

        if self.hf_model is not None:
            self.hf_model = self.hf_model.to(self.device)
            if "lora_config" in self.config.model.lm and not self.zero_shot:
                kwargs = {**config.model.lm.lora_config} if (self.config.model.lm.lora_config is not None) else {}
                if "r" in kwargs:
                    kwargs["lora_alpha"] = kwargs["r"] * 2
                self.lora_config = LoraConfig(
                    **kwargs
                )
                self.hf_model = get_peft_model(self.hf_model, self.lora_config)
                self.hf_model = self.hf_model.to(torch.bfloat16)
                self.hf_model.print_trainable_parameters()
            self.max_tokens = config.model.lm.get("max_tokens", self.hf_model.config.max_position_embeddings)
        else:
            self.max_tokens = config.model.lm.max_tokens

        use_lora_ehr = "lora_config" in self.config.model.lm and not self.zero_shot
        if use_lora_ehr and self.model is not None:
            clmbr_lora_config = {
                "target_modules": ["input_proj", "output_proj"],
            }
            self.clmbr_lora_config = LoraConfig(**clmbr_lora_config)
            self.model = get_peft_model(self.model, self.clmbr_lora_config)
            self.model.print_trainable_parameters()

        self.max_notes = config.model.lm.get("max_notes", 1)
        self.chunking_strategy = config.model.lm.get("chunking_strategy", "by_note")
        if ("openai" not in self.config.model.lm.base_tokenizer or "oss" in self.config.model.lm.base_tokenizer) and "api_url" not in self.config.model.lm:
            self.hf_tokenizer = AutoTokenizer.from_pretrained(config.model.lm.base_tokenizer, truncation_side="right", model_max_length=self.max_tokens)
        else:
            self.hf_tokenizer = OpenAITokenizerWrapper(config)
        #self.crossmodal_attention = CrossAttention(8, self.hf_model.config.hidden_size, self.model.transformer.config.hidden_size)

        # Final head, concatenate the two models

        self.epoch_count = -1
        # cat_input_size = self.hf_model.config.hidden_size + self.model.transformer.config.hidden_size
        if config.model.lm.get("clf_head", "linear") == "linear" and not self.zero_shot:
            self.head = nn.Linear(self.hf_model.config.hidden_size, self.num_classes).to(self.device)
        elif config.model.lm.clf_head == "it" or self.zero_shot:
            # Find the logit indices for yes and no
            self.head_positions = [self.hf_tokenizer.convert_tokens_to_ids("no"), self.hf_tokenizer.convert_tokens_to_ids("yes")]
            head_size = len(self.head_positions) + (0 if self.model is None else self.model.transformer.config.hidden_size)
            self.head = nn.Linear(head_size + len(self.head_positions), 2).to(self.device)

        # Validation metrics
        self.val_metrics = torchmetrics.MetricCollection({
            "auroc": torchmetrics.AUROC(task="binary"),
            "auprc": torchmetrics.AveragePrecision(task="binary"),
            "ece": torchmetrics.CalibrationError(task="binary", n_bins=10),
        })

        # Neurosurgeon/Orthopaedic Surgeon Filter
        self.filter_neuro_notes = config.model.get("filter_neuro_notes", None)

    def configure_optimizers(self):
        optimizer_name = self.config.model.optimizer.get("name", "SophiaG")
        lr = self.config.model.optimizer.lr
        weight_decay = self.config.model.optimizer.weight_decay
        if optimizer_name == "AdamW":
            from torch.optim import AdamW as AdamWOpt
            optimizer = AdamWOpt(self.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            optimizer = SophiaG(
                self.parameters(),
                lr=lr,
                betas=self.config.model.optimizer.betas,
                weight_decay=weight_decay,
            )
        warmup_steps = self.config.model.optimizer.get("warmup_steps", 0)
        if warmup_steps <= 0:
            return optimizer
        scheduler = LinearLR(optimizer, start_factor=1e-6, end_factor=1.0, total_iters=warmup_steps)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
        }

    def on_train_epoch_start(self) -> None:
        self.epoch_count += 1

    def _pool_hidden_states(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Pool token hidden states into a single vector.

        Strategy is controlled by ``config.model.lm.pooling`` (default ``"last"``):
        - ``"last"``: last-token representation — correct for causal / decoder-only LLMs.
        - ``"cls"``: first-token (CLS) representation.
        - ``"mean"``: attention-mask-weighted mean over all non-padding tokens.
          Falls back to a plain mean when no mask is available.
        """
        strategy = self.config.model.lm.get("pooling", "last")
        if strategy == "cls":
            return hidden_states[:, 0, :]
        elif strategy == "mean":
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()
                return (hidden_states * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            return hidden_states.mean(dim=1)
        else:  # "last" (default)
            return hidden_states[:, -1, :]

    def forward(self, col_batch, transformer_tokens, logits=False, patient_id=None, **kwargs):
        if isinstance(transformer_tokens, list):
            transformer_tokens = transformer_tokens[0]
        if isinstance(self.hf_model, GenerationMixin):
            transformer_tokens["output_hidden_states"] = True
        text_outputs = self.hf_model(**transformer_tokens)

        # if self.epoch_count == 0:
        #     outputs = text_outputs.loss

        if self.config.model.lm.get("clf_head", "linear") == "linear" and not self.zero_shot:
            hidden_states = text_outputs.last_hidden_state
            if hidden_states.dtype != torch.float32:
                hidden_states = hidden_states.float()

            pooled = self._pool_hidden_states(hidden_states, transformer_tokens.get("attention_mask"))
            if self.head.weight.size(-1) == hidden_states.size(-1):
                outputs = self.head(pooled)
            else:
                outputs = pooled
            if logits:
                return outputs, pooled
        elif self.config.model.lm.clf_head == "it" or self.zero_shot:
            outputs = text_outputs.logits[:, -1, self.head_positions]

            if logits:
                return outputs, text_outputs.hidden_states[-1][:, -1, :]
        return outputs

    def collate(self, batch):
        # Note: Batch size > 1 does not work with FEMR
        labels = batch[0]["label"]
        # Drop all events before the diagnosis + configured time
        labels["boolean_value"] = torch.tensor(labels["boolean_value"]).long().to(self.device)

        for filter in self.meds_filters:
            batch = filter.filter(batch)
            if batch is None:
                return [], labels, []

        # MEDS 0.4.0: patient data is a flat polars DataFrame
        patient_data = batch[0]["patient"]

        # Iterate and find elements in the batch with text_data
        text_original = []
        for row in patient_data.iter_rows(named=True):
            text_value = row.get("text_value")
            if text_value is not None and len(text_value) > 0:
                if self.filter_neuro_notes is not None:
                    # Check metadata column if present (may not exist in all MEDS 0.4.0 datasets)
                    metadata = row.get("metadata", "")
                    is_neuronote = "Neurological Surgery/Neurological Surgery" in metadata or "Orthopaedic Surgery/Orthopaedic Surgery" in metadata or "Neurology" in metadata
                    if self.filter_neuro_notes == "only" and is_neuronote:
                        text_original.append(text_value)
                    elif self.filter_neuro_notes == "exclude" and not is_neuronote:
                        text_original.append(text_value)
                else:
                    text_original.append(text_value)

        if hasattr(self, "text_filter"):
            text = self.text_filter(text_original)
        else:
            text = text_original

        if self.config.model.lm.get("clf_head", "linear") == "it" and len(text) > 0:
            if len(text) > 1:
                raise ValueError("Too many notes")
            text[0] = text[0].replace("{output}", " ")

        transformer_tokens = []
        if self.chunking_strategy == "single":
            text = " ".join(text)
            # Clip text to max length
            if len(text) > self.hf_model.config.max_position_embeddings:
                text = text[:self.hf_model.config.max_position_embeddings]
            transformer_tokens = self.hf_tokenizer(text, return_tensors="pt", max_length=self.max_tokens).to(self.device)
        elif self.chunking_strategy == "subdivide":
            text = " ".join(text)
            # Clip text to max length
            if len(text) > self.hf_model.config.max_position_embeddings * self.max_notes:
                text = text[:self.hf_model.config.max_position_embeddings * self.max_notes]
            for i in range(self.max_notes):
                transformer_tokens.append(self.hf_tokenizer(text[i * self.max_tokens:(i + 1) * self.max_tokens], return_tensors="pt", max_length=self.max_tokens).to(self.device))
        elif self.chunking_strategy == "by_note":
            if len(text) > 0:
                first_note = max(len(text) - self.max_notes, 0)
                for i in range(first_note, len(text)):
                    transformer_tokens.append(self.hf_tokenizer(text[i], return_tensors="pt", max_length=self.max_tokens).to(self.device))

        return [], labels, transformer_tokens

    def on_train_epoch_end(self) -> None:
        pass

    def training_step(self, batch, batch_idx):
        # Skip if we have too many of the current class
        if int(batch[0]["label"]["boolean_value"]) == np.argmax(self.class_count):
            return None
        col_batch, labels, transformer_tokens = self.collate(batch)
        if self.model is not None and col_batch is None:
            return None
        if isinstance(transformer_tokens, list) and len(transformer_tokens) == 0:
            return None
        if isinstance(transformer_tokens, dict) and transformer_tokens["input_ids"].size(1) == 0:
            return None

        outputs = self.forward(col_batch, transformer_tokens, patient_id=labels["subject_id"]).squeeze()

        loss = self.loss(outputs, labels["boolean_value"])
        if torch.isnan(loss):
            return None

        self.log("train/loss", loss,
                 on_step=True,
                 on_epoch=True,
                 prog_bar=True,
                 logger=True,
                 batch_size=self.config.model.batch_size)

        self.class_count[int(labels["boolean_value"])] += 1 * self.class_sample_weight[int(labels["boolean_value"])]
        return loss
        # except torch.cuda.OutOfMemoryError as e:
        #     logger = self.logger.experiment
        #     logger.error(f"Out of memory error at batch {batch_idx}")
        #     return None

    def validation_step(self, batch, batch_idx):
        # Skip if we have too many of the current class
        col_batch, labels, transformer_tokens = self.collate(batch)
        if self.model is not None and col_batch is None:
            return None
        if isinstance(transformer_tokens, list) and len(transformer_tokens) == 0:
            return None
        if isinstance(transformer_tokens, dict) and transformer_tokens["input_ids"].size(1) == 0:
            return None
        outputs = self.forward(col_batch, transformer_tokens, patient_id=labels.get("subject_id")).squeeze()
        loss = self.loss(outputs, labels["boolean_value"])
        self.log("val/loss", loss,
                 on_step=True,
                 on_epoch=True,
                 prog_bar=True,
                 logger=True,
                 batch_size=self.config.model.batch_size)

        # Update validation metrics
        preds = torch.softmax(outputs.unsqueeze(0) if outputs.dim() == 1 else outputs, dim=-1)[:, 1]
        target = labels["boolean_value"].unsqueeze(0) if labels["boolean_value"].dim() == 0 else labels["boolean_value"]
        self.val_metrics.update(preds, target)



    def on_validation_epoch_end(self) -> None:
        try:
            metrics = self.val_metrics.compute()
            for name, value in metrics.items():
                self.log(f"val/{name}", value,
                         on_step=False,
                         on_epoch=True,
                         prog_bar=True,
                         logger=True)
            self.val_metrics.reset()
        except ValueError:
            pass

    def test_step(self, batch, batch_idx):
        try:
            col_batch, labels, transformer_tokens = self.collate(batch)
            if self.model is not None and col_batch is None:
                return None
            if isinstance(transformer_tokens, list) and len(transformer_tokens) == 0:
                return None
            if isinstance(transformer_tokens, dict) and transformer_tokens["input_ids"].size(1) == 0:
                return None
            outputs = self.forward(col_batch, transformer_tokens,
                                   patient_id=labels.get("subject_id"))
            loss = self.loss(outputs, labels["boolean_value"])
            self.log("test/loss", loss,
                     on_step=True,
                     on_epoch=True,
                     prog_bar=True,
                     logger=True)

            return loss
        except torch.cuda.OutOfMemoryError as e:
            return torch.tensor(0.0).to(self.device)

    def predict_step(self, *args: Any, logits=True, **kwargs: Any):
        batch, = args
        col_batch, labels, transformer_tokens = self.collate(batch)
        if self.model is not None and col_batch is None:
            return None
        if isinstance(transformer_tokens, list) and len(transformer_tokens) == 0:
            return None
        if isinstance(transformer_tokens, dict) and transformer_tokens["input_ids"].size(1) == 0:
            return None
        outputs, logits_o = self.forward(col_batch, transformer_tokens, logits=logits,
                                         patient_id=labels.get("subject_id"))

        # Assume classification for now
        if logits:
            outputs = {"logits": outputs.to(self.device), "representations": logits_o.to(self.device)}
        else:
            outputs = torch.argmax(outputs.to(self.device), dim=1)
        return outputs

class NotesChunkedLigtningModule(NotesConcatLightningModule):
    def __init__(self, config: Any):
        super().__init__(config)

        self.attentions = ModuleList([
            TransformerDecoderLayer(self.hf_model.config.hidden_size, 8, 768)
            for _ in range(self.config.model.attention_layers)
        ])

    def forward(self, col_batch, transformer_tokens, logits=False, **kwargs):
        text_outputs = []
        for tokens in transformer_tokens:
            text_outputs.append(self.hf_model(**tokens).last_hidden_state[:, -1, :])

        # If there are less than max_notes embeddings, pad with zeros
        if len(text_outputs) < self.max_notes:
            text_outputs.extend([torch.zeros(1, self.hf_model.config.hidden_size).to(self.device) for _ in range(self.max_notes - len(text_outputs))])

        text_outputs = torch.stack(text_outputs, dim=1)

        for att in self.attentions:
            text_outputs = att(text_outputs, text_outputs)

        outputs = self.head(text_outputs[:, -1, :])
        if logits:
            return outputs, text_outputs[:, -1, :]
        return outputs

class NotesSimilarityLightningModule(NotesConcatLightningModule):
    def __init__(self, config: Any):
        import sentence_transformers
        super().__init__(config)

        self.sim_sentence = " ".join(config.model.lm.terms)
        self.sim_model = sentence_transformers.SentenceTransformer(config.model.lm.sim_model, device=self.device)
        for param in self.sim_model.parameters():
            param.requires_grad = False
        self.sim_sentence_embed = self.sim_model.encode(self.sim_sentence)

        self.sentence_segment_model = wtpsplit.SaT("sat-1l-sm")
        self.sentence_segment_model.to("cuda")
        for param in self.sentence_segment_model.parameters():
            param.requires_grad = False

    def text_filter(self, text):
        # Iterate through all notes, pick the N most similar
        if len(text) == 0:
            return text

        text = " ".join(text)
        text = self.sentence_segment_model.split(text)

        embeddings = self.sim_model.encode(text)
        similarities = util.pytorch_cos_sim(embeddings, self.sim_sentence_embed)

        # Rank
        similarities_rank = torch.argsort(similarities.squeeze(), descending=True)
        ranks = similarities_rank.tolist()
        if isinstance(ranks, int):
            return text

        token_count = 0
        text_new = []
        text_cur = ""

        clf_head = self.config.model.lm.get("clf_head", "linear")
        if clf_head == "it" or (clf_head == "api" and self.config.model.lm.openai_type == "prompt"):
            format_empty = self.config.train.prompt.format(input="", output="yes")
            token_count = self.hf_tokenizer(format_empty, return_tensors="pt", max_length=self.max_tokens)["input_ids"].size(1)

        while len(text_new) < self.max_notes:
            if len(ranks) == 0:
                break
            idx = ranks.pop(0)
            token_count_next = self.hf_tokenizer(text[idx], return_tensors="pt", max_length=self.max_tokens)["input_ids"].size(1)
            text_next = text[idx] + "."
            if token_count + token_count_next >= self.max_tokens:

                if clf_head == "api": # Skip the last one
                    pass
                elif clf_head == "it":
                    text_new.append(text_cur)
                else:
                    text_cur += text_next
                    text_new.append(text_cur)
                text_cur = ""
                token_count = 0 # Fine because max_notes will be 1
            else:
                text_cur += text_next
                token_count += token_count_next

        if len(text_new) == 0 and token_count <= self.max_tokens:
            text_new.append(text_cur)

        if self.config.model.lm.get("clf_head", "linear") == "it":
            if len(text_new) > 1:
                raise ValueError("Too many notes")
            if len(text_new) == 1:
                text_new[0] = self.config.train.prompt.format(input=text_new[0], output=" ")

        return text_new

class HFEmbeddingLightningModule(NotesSimilarityLightningModule):
    """HuggingFace embedding-model backbone for clinical notes classification.

    Differences from NotesConcatLightningModule:
    - Uses mean pooling (attention-mask weighted) rather than last-token by
      default.  Set ``config.model.lm.pooling`` to override.
    - When ``freeze: true``: replaces the inherited linear head with a
      deeper MLP matching the OpenAILightningModule architecture
      (hidden → 512 → ReLU → 256 → ReLU → 128 → ReLU → num_classes).
      This mirrors the reasoning in OpenAILightningModule: fixed features
      benefit from a richer projection head.
      Override with ``head_hidden: [...]`` in the YAML.
    - When ``freeze: false``: full fine-tune of encoder + linear head.
      Add ``lora_config:`` to use LoRA instead.
    """

    def __init__(self, config: Any):
        super().__init__(config)

        # For a frozen encoder the inherited single linear head has limited
        # capacity.  Replace it with the same MLP architecture used by
        # OpenAILightningModule so fixed features get enough projection depth.
        if config.model.lm.freeze is True:
            hidden_size = self.hf_model.config.hidden_size
            head_hidden = config.model.lm.get("head_hidden", [512, 256, 128])
            layers: list = []
            in_size = hidden_size
            for h in head_hidden:
                layers += [nn.Linear(in_size, h), nn.ReLU()]
                in_size = h
            layers.append(nn.Linear(in_size, self.num_classes))
            self.head = nn.Sequential(*layers).to(self.device)

    def forward(self, col_batch, transformer_tokens, logits=False, patient_id=None, **kwargs):
        if isinstance(transformer_tokens, list):
            transformer_tokens = transformer_tokens[0]

        outputs = self.hf_model(**transformer_tokens)
        hidden = outputs.last_hidden_state
        if hidden.dtype != torch.float32:
            hidden = hidden.float()

        pooled = self._pool_hidden_states(hidden, transformer_tokens.get("attention_mask"))
        out = self.head(pooled)
        if logits:
            return out, pooled
        return out


class CrossAttention(nn.Module):
    def __init__(self, a_hidden_size: int, b_hidden_size: int, num_heads: int = 1):
        super(CrossAttention, self).__init__()
        self.attention_a = MultiheadAttention(a_hidden_size, num_heads)
        self.attention_b = MultiheadAttention(b_hidden_size, num_heads)

        self.w_qa = nn.Linear(a_hidden_size, a_hidden_size)
        self.w_kb = nn.Linear(b_hidden_size, a_hidden_size)
        self.w_vb = nn.Linear(b_hidden_size, a_hidden_size)

        self.w_qb = nn.Linear(b_hidden_size, b_hidden_size)
        self.w_ka = nn.Linear(a_hidden_size, b_hidden_size)
        self.w_va = nn.Linear(a_hidden_size, b_hidden_size)

    def forward(self, x_a, x_b):
        qa = self.w_qa(x_a)
        kb = self.w_kb(x_b)
        vb = self.w_vb(x_b)

        qb = self.w_qb(x_b)
        ka = self.w_ka(x_a)
        va = self.w_va(x_a)

        att_a, _ = self.attention_a(qa, kb, vb)
        att_b, _ = self.attention_b(qb, ka, va)

        return att_a, att_b

class MultilayerCrossAttention(nn.Module):
    def __init__(self, hidden_size_a: int, hidden_size_b: int, num_layers: int = 4):
        super(MultilayerCrossAttention, self).__init__()
        self.crossmodal_attentions = ModuleList([
            CrossAttention(hidden_size_b if i % 2 == 0 else hidden_size_a,
                           hidden_size_a if i % 2 == 0 else hidden_size_b)
            for i in range(num_layers)
        ])
    def forward(self, x_a, x_b):
        for ca in self.crossmodal_attentions:
            x_a, x_b = ca(x_b, x_a)
        return torch.cat([x_a, x_b], dim=-1)

class MultilayerCrossAttentionLayerNorm(nn.Module):
    def __init__(self, hidden_size_a: int, hidden_size_b: int, num_layers: int = 4):
        super(MultilayerCrossAttentionLayerNorm, self).__init__()
        self.multilayer_cross_attention = MultilayerCrossAttention(hidden_size_a, hidden_size_b, num_layers)
        self.layernorm_a = nn.LayerNorm(hidden_size_a)
        self.layernorm_b = nn.LayerNorm(hidden_size_b)
    def forward(self, x_a, x_b):
        x_a = self.layernorm_a(x_a)
        x_b = self.layernorm_b(x_b)
        return self.multilayer_cross_attention(x_a, x_b)

class BimodalGate(nn.Module):
    def __init__(self, a_hidden_size: int, b_hidden_size: int):
        super(BimodalGate, self).__init__()
        self.w_a = nn.Linear(a_hidden_size, a_hidden_size)
        self.w_b = nn.Linear(b_hidden_size, b_hidden_size)
        self.w_z = nn.Linear(a_hidden_size + b_hidden_size, 1)
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()

    def forward(self, x_a, x_b):
        h_a = self.tanh(self.w_a(x_a))
        h_b = self.tanh(self.w_b(x_b))
        gate = self.sigmoid(self.w_z(torch.cat([h_a, h_b], dim=-1))).squeeze()
        self.last_gate = gate  # stored for L2 penalty in CombinedLightningModule.training_step
        h_out = torch.cat([gate * h_a, (1 - gate) * h_b], dim=-1)
        return h_out

class CombinedLightningModule(NotesSimilarityLightningModule):
    def __init__(self, config: Any):
        super().__init__(config)
        # Final head, concatenate the two models

        self.cat_input_size = self.hf_model.config.hidden_size + self.model.transformer.config.hidden_size
        self.combination_gate_name = self.config.model.get("combination_gate", "BimodalGate")
        self.combination_gate = eval(self.combination_gate_name)(self.model.transformer.config.hidden_size, self.hf_model.config.hidden_size)
        self.head = nn.Linear(self.cat_input_size, self.num_classes).to(self.device)
        self.head_act = nn.ReLU()

    def checkpoint_name(self):
        return super().checkpoint_name() + f"-{self.combination_gate_name}" + (f"-NeuroNotes{self.filter_neuro_notes}" if self.filter_neuro_notes is not None else "")

    def training_step(self, batch, batch_idx):
        loss = super().training_step(batch, batch_idx)
        if loss is None:
            return None

        gate_penalty_weight = self.config.model.get("gate_penalty_weight", 0.01)
        if gate_penalty_weight > 0 and hasattr(self.combination_gate, "last_gate"):
            # L2 penalty pushing the gate toward 0.5 (balanced modality use).
            # Without this, sigmoid saturation → one modality zeroed out →
            # zero gradient for gated-out branch → irreversible collapse.
            gate_penalty = gate_penalty_weight * (self.combination_gate.last_gate - 0.5) ** 2
            self.log("train/gate_value", self.combination_gate.last_gate,
                     on_step=True, on_epoch=False, prog_bar=False, logger=True)
            self.log("train/gate_penalty", gate_penalty,
                     on_step=True, on_epoch=False, prog_bar=False, logger=True)
            loss = loss + gate_penalty

        return loss

    def collate(self, batch):
        _, labels, transformer_tokens = super().collate(batch)
        col_batch, _ = super()._collate_no_filter(batch, labels)

        return col_batch, labels, transformer_tokens

    def forward(self, col_batch, transformer_tokens, logits=False, **kwargs):
        hf_outputs = super(NotesSimilarityLightningModule, self).forward(col_batch, transformer_tokens, logits)
        if len(hf_outputs) == 2:
            hf_outputs, hf_logits = hf_outputs

        idx, outputs = self.model(**col_batch)

        att_a, att_b = outputs["representations"][-1:, :], hf_outputs
        final_hidden_state = self.combination_gate(att_a, att_b)
        if isinstance(final_hidden_state, tuple):
            final_hidden_state = torch.cat(final_hidden_state, dim=-1)

        final_hidden_state = self.head_act(final_hidden_state)
        outputs = self.head(final_hidden_state)
        if logits:
            return outputs, final_hidden_state
        return outputs

class AnnotatedMultilabelModel(NotesSimilarityLightningModule):
    def __init__(self, config: Any):
        super().__init__(config)

        # Load the entropy code
        entropy_df = polars.read_parquet(config.paths.code_count_annotated_path)
        self.k_codes = 128
        entropy_df = entropy_df.filter(polars.col("entropy") > 0.0).top_k(self.k_codes, by="entropy")
        self.selected_codes = entropy_df["code"].to_list()

        # Initalize heads for all codes
        # self.heads = nn.ModuleList()
        # for _ in range(self.k_codes):
        #     self.heads.append(nn.Linear(self.hf_model.config.hidden_size, 2))
        self.head = nn.Linear(self.hf_model.config.hidden_size, 2 * self.k_codes)
        self.loss = nn.CrossEntropyLoss(reduction="none")
        self.results = defaultdict(list)

    def collate(self, batch):
        multilabel_out = {k: False for k in self.selected_codes}

        # MEDS 0.4.0: patient data is a flat polars DataFrame
        patient_data = batch[0]["patient"]

        # Iterate through all codes in flat rows
        for row in patient_data.iter_rows(named=True):
            code = row["code"]
            if code in self.selected_codes:
                multilabel_out[code] = True

        multilabel_out_t = torch.Tensor(list(multilabel_out.values()))

        _, labels_original, transformer_tokens = super().collate(batch)

        return multilabel_out_t, transformer_tokens

    def forward(self, transformer_tokens, logits=False, **kwargs):
        if isinstance(transformer_tokens, list):
            transformer_tokens = transformer_tokens[0]
        if isinstance(self.hf_model, GenerationMixin):
            transformer_tokens["output_hidden_states"] = True
        text_outputs = self.hf_model(**transformer_tokens)

        # if self.epoch_count == 0:
        #     outputs = text_outputs.loss

        if self.config.model.lm.get("clf_head", "linear") == "linear":
            hidden_states = text_outputs.last_hidden_state
            final_hidden_state = hidden_states[:, -1, :]

            # output_preds = []
            # for i, head in enumerate(self.heads):
            #     output_preds.append(head(final_hidden_state))
            #
            # outputs = torch.cat(output_preds, dim=0)
            outputs = self.head(final_hidden_state).view(-1, 2).squeeze()

            if logits:
                return outputs, hidden_states[:, -1, :]
        elif self.config.model.lm.clf_head == "it":
            raise NotImplementedError

        return outputs

    def base_step(self, batch, batch_idx, stage: str):
        labels, transformer_tokens = self.collate(batch)
        if isinstance(transformer_tokens, list) and len(transformer_tokens) == 0:
            return None
        if isinstance(transformer_tokens, dict) and transformer_tokens["input_ids"].size(1) == 0:
            return None
        outputs = self.forward(transformer_tokens)
        loss_unreduced = self.loss(outputs, labels.to(self.device).long())
        for i, code in enumerate(self.selected_codes):
            loss_i = loss_unreduced[i].item()
            self.log(f"{stage}/{code}/loss", loss_i,
                     on_step=True,
                     on_epoch=True,
                     prog_bar=True,
                     logger=True,
                     batch_size=self.config.model.batch_size)

        loss_total = torch.mean(loss_unreduced)
        self.log(f"{stage}/loss", loss_total,
                 on_step=True,
                 on_epoch=True,
                 prog_bar=True,
                 logger=True,
                 batch_size=self.config.model.batch_size)

        if stage == "test":
            self.results["loss"].append([loss_total.item()])
            self.results["losses"].append([loss_unreduced.tolist()])
            self.results["labels"].append([labels.tolist()])
            self.results["id"].append([batch["label"]["patient_id"] for batch in batch])
            self.results["logits"].append([outputs.tolist()])

        return loss_total

    def training_step(self, batch, batch_idx):
        return self.base_step(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        return self.base_step(batch, batch_idx, "val")

    def test_step(self, batch, batch_idx):
        return self.base_step(batch, batch_idx, "test")

    def on_test_end(self) -> None:
        metadata = {
            "model_name": str(self.checkpoint_name()),
            "task": "note_to_code",
            "k_codes": str(self.k_codes),
            "codes": str(self.selected_codes),
            "wandb_id": str(self.config.wandb_id if hasattr(self.config, "wandb_id") else None),
            "config": str(self.config),
        }
        pyarrow_table = pa.Table.from_pydict(self.results, metadata=metadata)
        checkpoint_name = self.checkpoint_name()
        nice_mname = checkpoint_name.replace("/", "_")
        if self.config.debug:
            return
        pq.write_table(pyarrow_table, os.path.join(self.config.paths.results_annotated, f"{nice_mname}_results.parquet"))



    def predict_step(self, *args: Any, logits=True, **kwargs: Any):
        batch, = args
        labels, transformer_tokens = self.collate(batch)
        if isinstance(transformer_tokens, list) and len(transformer_tokens) == 0:
            return None
        if isinstance(transformer_tokens, dict) and transformer_tokens["input_ids"].size(1) == 0:
            return None
        outputs, logits_o = self.forward(transformer_tokens, logits=logits)

        # Assume classification for now
        if logits:
            outputs = {"logits": outputs.to(self.device), "representations": logits_o.to(self.device)}
        else:
            outputs = torch.argmax(outputs.to(self.device), dim=1)
        return outputs


# ── OpenAI cache helpers ─────────────────────────────────────────────────────
# These are module-level functions so they can be tested without instantiating
# OpenAILightningModule (which requires GPU, API credentials, etc.).

# Number of block files used to shard the cache.  200 blocks gives ~1 000
# patients/block for a 200 K test set — a manageable number of files while
# keeping each write small and atomic.
_CACHE_N_BLOCKS: int = 1000


def _cache_dir_from_path(cache_db_path: str) -> str:
    """Return the block-cache directory for a given cache_db config path.

    If *cache_db_path* ends with ``.pkl`` (legacy monolithic format) the
    directory is the same path with the extension stripped, so the old file
    and the new directory live side-by-side and migration is unambiguous.
    Otherwise the path is used as-is.
    """
    return cache_db_path[:-4] if cache_db_path.endswith(".pkl") else cache_db_path


def _cache_block_path(cache_dir: str, patient_id, n_blocks: int = _CACHE_N_BLOCKS) -> str:
    """Return the path of the block file that owns *patient_id*.

    Patients are assigned to blocks by ``patient_id % n_blocks``, producing
    at most *n_blocks* files regardless of dataset size.
    """
    block_id = int(patient_id) % n_blocks
    return os.path.join(cache_dir, f"block_{block_id:04d}.pkl")


def _load_openai_cache(cache_db_path: str, n_blocks: int = _CACHE_N_BLOCKS) -> dict:
    """Load the block-sharded cache; migrate a legacy monolithic .pkl if found.

    The cache is stored as ``<cache_dir>/block_NNNN.pkl`` files, each holding
    a dict of ``{patient_id: value}`` for the patients assigned to that block.
    At most *n_blocks* files are created regardless of dataset size (default
    200 ≈ 1 000 patients/file for a 200 K test set).

    If a monolithic ``.pkl`` from the old format is found at
    ``<cache_dir>.pkl`` it is split into block files and renamed to
    ``<original>.migrated`` so migration only happens once.

    Orphaned ``.tmp`` staging files from an interrupted write are ignored.
    Unreadable block files are skipped; affected patients will be re-fetched.
    """
    cache_dir = _cache_dir_from_path(cache_db_path)
    os.makedirs(cache_dir, exist_ok=True)

    # Migrate monolithic .pkl (written by older code) if still present
    old_pkl = cache_dir + ".pkl"  # original path when cache_db ended with .pkl
    if os.path.isfile(old_pkl):
        try:
            with open(old_pkl, "rb") as fh:
                old_cache = pickle.load(fh)
            # Write all blocks in one pass (O(n_blocks) writes) rather than
            # calling _write_openai_cache_entry per entry (O(n_entries) RMW cycles).
            _flush_openai_cache(cache_dir, old_cache, n_blocks=n_blocks)
            os.replace(old_pkl, old_pkl + ".migrated")
            print(
                f"[OpenAI cache] migrated {len(old_cache)} entries "
                f"from {old_pkl} → {cache_dir}/ ({n_blocks} blocks)"
            )
        except Exception as exc:
            print(f"[OpenAI cache] warning: could not migrate {old_pkl}: {exc}")

    # Load all block files
    cache: dict = {}
    try:
        fnames = os.listdir(cache_dir)
    except OSError:
        return cache
    for fname in fnames:
        if not (fname.startswith("block_") and fname.endswith(".pkl")):
            continue  # skip .tmp staging files and unrelated files
        try:
            with open(os.path.join(cache_dir, fname), "rb") as fh:
                block: dict = pickle.load(fh)
            cache.update(block)
        except Exception:
            pass  # corrupted block — affected patients will be re-fetched
    return cache


def _write_openai_cache_entry(
    cache_dir: str, patient_id, value, n_blocks: int = _CACHE_N_BLOCKS
) -> None:
    """Atomically update the block file that owns *patient_id*.

    The existing block is read, the new entry is merged in, and the result is
    written to a ``.tmp`` staging file before ``os.replace()`` renames it to
    the final path.  On POSIX and SMB2+ the rename is atomic, so a crash or
    SMB disconnect during the write leaves the block in its previous state —
    the new entry is lost but no existing entries are corrupted.

    A ``None`` *patient_id* is silently skipped — this can happen when
    ``forward`` is called without a patient context (e.g. from a base-class
    ``validation_step``).

    Note: prefer ``_flush_openai_cache`` for batch flushing — it groups all
    in-memory entries by block and writes each block file at most once per
    call, avoiding repeated read-modify-write cycles on the same file.
    """
    if patient_id is None:
        return
    block_path = _cache_block_path(cache_dir, patient_id, n_blocks)
    tmp = block_path + ".tmp"

    # Load existing block (may not exist yet)
    try:
        with open(block_path, "rb") as fh:
            block: dict = pickle.load(fh)
    except FileNotFoundError:
        block = {}

    block[patient_id] = value

    with open(tmp, "wb") as fh:
        pickle.dump(block, fh)
    os.replace(tmp, block_path)


def _flush_openai_cache(
    cache_dir: str, cache_db: dict, n_blocks: int = _CACHE_N_BLOCKS
) -> None:
    """Write the entire in-memory cache to block files in one pass.

    Entries in *cache_db* are grouped by ``patient_id % n_blocks``; each
    group is written to its block file with a single atomic
    write-to-tmp-then-rename.  Each block file is touched at most once per
    call regardless of how many new entries it received, making this far more
    efficient than calling ``_write_openai_cache_entry`` per entry.

    ``None`` keys (from calls where patient_id was unavailable) are skipped.
    """
    by_block: dict[int, dict] = {}
    for pid, val in cache_db.items():
        if pid is None:
            continue
        by_block.setdefault(int(pid) % n_blocks, {})[pid] = val

    for bid, entries in by_block.items():
        block_path = os.path.join(cache_dir, f"block_{bid:04d}.pkl")
        tmp = block_path + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(entries, fh)
        os.replace(tmp, block_path)


class OpenAILightningModule(NotesSimilarityLightningModule):
    def __init__(self, config: Any):

        import dotenv
        import requests
        from requests.auth import HTTPBasicAuth
        super().__init__(config)

        # Search for .env relative to this source file so CWD doesn't matter.
        _env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".env")
        dotenv.load_dotenv(dotenv_path=_env_file if os.path.isfile(_env_file) else None)

        self.token_count = []
        self.access_token = None  # lazily authenticated on first API call
        self._pending_writes = 0  # new entries since last flush

        # Load (and migrate if needed) the block-sharded cache.
        self.cache_db = _load_openai_cache(self.config.model.lm.cache_db)

        self.activation = nn.ReLU

        # Several layers of fully connected linear
        if self.config.model.lm.openai_type == "embedding":
            self.linear_mods = nn.Sequential(
                nn.Linear(self.config.model.lm.embed_size, 512),
                self.activation(),
                nn.Linear(512, 256),
                self.activation(),
                nn.Linear(256, 128),
                self.activation(),
                nn.Linear(128, 2)
            )
        else:
            self.linear_mods = nn.Sequential(nn.Linear(2, 2))
            # Initialize linear as identity and freeze all but bias
            self.linear_mods[0].weight.data = torch.eye(2)
            self.linear_mods[0].bias.data = torch.zeros(2)
            # Freeze all but bias
            for param in self.linear_mods.parameters():
                if param.dim() == 1:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
    def _authenticate(self):
        import requests
        # Get the API key
        key_request = {
            "grant_type": "client_credentials",
            "scope": os.environ["OPENAI_SCOPE"],
        }
        response = requests.post(os.environ["OPENAI_TOKEN_URL"], auth=HTTPBasicAuth(os.environ["OPENAI_USERNAME"], os.environ["OPENAI_PASSWORD"]), data=key_request)
        response_json = response.json()
        self.access_token = response_json["access_token"]

    def _post_with_retry(self, openai_request: dict, context: str = "") -> dict:
        """POST *openai_request* to the API, retrying on transient errors.

        *context* is included in log/error messages (e.g. a patient ID or batch
        description) so failures are easy to trace.
        """
        import requests as _requests
        if self.access_token is None:
            self._authenticate()
        header = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }
        response = _requests.post(self.config.model.lm.api_url, json=openai_request, headers=header)
        _retry = 0
        _MAX_RETRIES = 10
        while response.status_code != 200:
            # Content filter: deterministic, never retryable — raise immediately.
            if response.status_code == 400:
                try:
                    err = response.json().get("error", {})
                    _is_content_filter = (
                        err.get("code") == "content_filter"
                        or err.get("innererror", {}).get("code") == "ResponsibleAIPolicyViolation"
                    )
                    # GPT-5.1 / Azure: model produced output that was flagged —
                    # "The model produced invalid content." Retrying the same
                    # prompt always gets the same result; skip instead.
                    _is_invalid_output = "invalid content" in err.get("message", "").lower()
                    if _is_content_filter or _is_invalid_output:
                        _snip = response.text[:500].replace('\n', ' ').replace('\r', '')
                        _kind = "content filter (input)" if _is_content_filter else "invalid output"
                        tqdm.tqdm.write(f"[OpenAI] {context} {_kind}: {_snip}")
                        raise ContentFilteredError(
                            f"{_kind} for {context}: {_snip}"
                        )
                except (ValueError, AttributeError, KeyError):
                    pass  # Unrecognised 400; fall through to normal retry
            _snip = response.text[:500].replace('\n', ' ').replace('\r', '')
            tqdm.tqdm.write(f"[OpenAI] {context} status={response.status_code} retry={_retry}/{_MAX_RETRIES}: {_snip}")
            if _retry >= _MAX_RETRIES:
                raise RuntimeError(
                    f"API call failed after {_MAX_RETRIES} retries ({context}): "
                    f"status={response.status_code} body={response.text[:1000]}"
                )
            _retry += 1
            if response.status_code == 401:
                time.sleep(20 + random.uniform(0, 10))
                self._authenticate()
                header = {"Authorization": f"Bearer {self.access_token}",
                          "Content-Type": "application/json"}
            elif response.status_code in (429, 500, 418):
                # Jitter prevents all concurrent threads from retrying in lockstep.
                time.sleep(60 + random.uniform(0, 30))
            else:
                time.sleep(20 + random.uniform(0, 10))
            response = _requests.post(self.config.model.lm.api_url, json=openai_request, headers=header)
        return response.json()

    def populate_cache(self, dataloader, api_batch_size: int = None) -> None:
        """Pre-populate the embedding cache using batched API calls.

        Iterates *dataloader* (expected batch_size=1), accumulates up to
        *api_batch_size* uncached patients per flush.

        - ``embedding``: one batched API call per flush (N inputs → N embeddings).
        - ``prompt``: ``api_batch_size`` concurrent HTTP requests per flush via a
          thread pool. ``requests.post`` releases the GIL during I/O so threads
          run truly in parallel, giving the same wall-clock speedup as API batching.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        openai_type = self.config.model.lm.openai_type
        lm_model = self.config.model.lm.get("model", None)

        # Default batch size: read from YAML (api_batch_size) or fall back to
        # type-appropriate defaults.  For embeddings a large batch amortises the
        # per-request overhead; for prompts it sets ThreadPoolExecutor width.
        if api_batch_size is None:
            api_batch_size = self.config.model.lm.get(
                "api_batch_size",
                4 if openai_type == "embedding" else 8,
            )

        pending_ids: list = []
        pending_payloads: list = []  # token-id lists (embedding) or request dicts (prompt)

        # Proactive inter-request delay to stay under the configured RPM limit.
        # Defaults to 120 RPM (0.5 s between requests); set requests_per_minute
        # in the model YAML to override.  Applies to embedding batches only —
        # the prompt path uses a bounded ThreadPoolExecutor so its concurrency
        # already acts as a natural throttle.
        _rpm = self.config.model.lm.get("requests_per_minute", 120)
        _min_interval = 60.0 / _rpm  # seconds between API calls

        def _flush():
            if not pending_ids:
                return

            if openai_type == "embedding":
                time.sleep(_min_interval)  # stay under RPM limit before each call
                req = {"input": pending_payloads}
                if lm_model is not None:
                    req["model"] = lm_model
                try:
                    data = self._post_with_retry(req, context=f"batch of {len(pending_ids)} patients")["data"]
                    for i, pid in enumerate(pending_ids):
                        self.cache_db[pid] = data[i]["embedding"]
                        self._pending_writes += 1
                except ContentFilteredError:
                    # One patient in the batch triggered content filtering — retry
                    # individually so we only skip the offending patient(s).
                    tqdm.tqdm.write(f"[OpenAI] Content filter in batch of {len(pending_ids)}, "
                          "falling back to individual requests")
                    for pid, payload in zip(pending_ids, pending_payloads):
                        ind_req = {"input": payload}
                        if lm_model is not None:
                            ind_req["model"] = lm_model
                        try:
                            result = self._post_with_retry(ind_req, context=f"patient={pid}")
                            self.cache_db[pid] = result["data"][0]["embedding"]
                        except ContentFilteredError:
                            tqdm.tqdm.write(f"[OpenAI] Content filter for patient {pid}, storing zero embedding")
                            self.cache_db[pid] = [0.0] * self.config.model.lm.embed_size
                        self._pending_writes += 1

            elif openai_type == "prompt":
                def _fetch_one(pid, req):
                    try:
                        out = self._post_with_retry(req, context=f"patient={pid}")
                    except ContentFilteredError:
                        tqdm.tqdm.write(f"[OpenAI] Content filter (input) for patient {pid}, using sentinel")
                        return pid, empty_value
                    # Azure OpenAI may also filter the *output* and return 200.
                    if out["choices"][0].get("finish_reason") == "content_filter":
                        tqdm.tqdm.write(f"[OpenAI] Content filter (output) for patient {pid}, using sentinel")
                        return pid, empty_value
                    # GPT-5.1 may refuse or return a structurally different response
                    # (e.g. logprobs=null, empty content) rather than triggering the
                    # content filter path.  Treat any unexpected structure as a sentinel
                    # so a single bad patient doesn't crash the whole batch.
                    try:
                        return pid, out["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
                    except (KeyError, IndexError, TypeError) as e:
                        tqdm.tqdm.write(
                            f"[OpenAI] Unexpected response structure for patient {pid} "
                            f"({type(e).__name__}: {e}), using sentinel. "
                            f"finish_reason={out['choices'][0].get('finish_reason')!r} "
                            f"logprobs={str(out['choices'][0].get('logprobs'))[:200]}"
                        )
                        return pid, empty_value

                max_concurrent = self.config.model.lm.get("max_concurrent", 8)
                with ThreadPoolExecutor(max_workers=min(len(pending_ids), max_concurrent)) as pool:
                    futures = {pool.submit(_fetch_one, pid, req): pid
                               for pid, req in zip(pending_ids, pending_payloads)}
                    for future in as_completed(futures):
                        pid, result = future.result()
                        self.cache_db[pid] = result
                        self._pending_writes += 1

            if self._pending_writes >= _CACHE_N_BLOCKS:
                self.flush_cache()  # resets _pending_writes → 0
            pending_ids.clear()
            pending_payloads.clear()

        # Fallback value stored for patients with no usable notes.
        if openai_type == "embedding":
            empty_value = [0.0] * self.config.model.lm.embed_size
        else:
            empty_value = [{"token": "Yes", "logprob": -1e10},
                           {"token": "No",  "logprob": -1e10}]

        n_cached = n_skipped = n_fetched = 0
        for batch, in tqdm.tqdm(dataloader, desc="Filling cache"):
            col_batch, labels, transformer_tokens = self.collate([batch])
            patient_id = labels.get("subject_id")

            if patient_id in self.cache_db:
                n_cached += 1
                continue

            # Patient filtered out by MEDS filters, or has no notes at all.
            if not transformer_tokens or transformer_tokens[0]["input_ids"].size(-1) == 0:
                self.cache_db[patient_id] = empty_value
                self._pending_writes += 1
                n_skipped += 1
                if self._pending_writes >= _CACHE_N_BLOCKS:
                    self.flush_cache()  # resets _pending_writes → 0
                continue

            if openai_type == "embedding":
                ids = transformer_tokens[0]["input_ids"].cpu().squeeze()
                if ids.dim() == 0:
                    ids = ids.unsqueeze(0)
                pending_payloads.append(ids.tolist()[:self.config.model.lm.max_tokens])

            elif openai_type == "prompt":
                prompt_tokens = transformer_tokens[0]["input_ids"].cpu().squeeze().tolist()
                prompt_msg = self.hf_tokenizer.tokenizer.decode(prompt_tokens)
                req = {
                    "messages": [
                        {"role": "system", "content": self.config.train.prompt_completion},
                        {"role": "user",   "content": prompt_msg},
                    ],
                    "logprobs": True,
                    "top_logprobs": 5,
                    "max_completion_tokens": self.config.model.lm.get("max_output_tokens", 150),
                }
                if lm_model is not None:
                    req["model"] = lm_model
                pending_payloads.append(req)

            pending_ids.append(patient_id)
            n_fetched += 1

            if len(pending_ids) >= api_batch_size:
                _flush()

        _flush()
        self.flush_cache()
        tqdm.tqdm.write(f"[OpenAI] populate_cache done: {n_fetched} fetched, {n_cached} already cached, {n_skipped} empty/filtered")

    def _cache_coverage(self, dataset, split: str) -> bool:
        """Read label shards cheaply and report per-class cache coverage.

        Only implemented for MEDS 0.1.0 datasets (``_MEDSv1IterableDataset``),
        which embed the label struct in each ``patients_N.parquet`` shard.
        Reads only the ``label`` column — no patient event data is loaded.

        Returns True if every patient in the split is already cached.
        """
        from structured.data import _MEDSv1IterableDataset
        if not isinstance(dataset, _MEDSv1IterableDataset):
            tqdm.tqdm.write(f"[OpenAI] {split}: coverage check skipped (not MEDS 0.1.0)")
            return False

        counts = {True: [0, 0], False: [0, 0]}  # bool_value → [cached, total]
        for shard_path in dataset.shard_paths:
            try:
                df = polars.read_parquet(shard_path, columns=["label"])
                label_df = df.select([
                    polars.col("label").struct.field("patient_id").alias("subject_id"),
                    polars.col("label").struct.field("boolean_value"),
                ])
                for pid, bool_val in label_df.iter_rows():
                    if bool_val is None:
                        continue
                    key = bool(bool_val)
                    counts[key][1] += 1
                    if pid in self.cache_db:
                        counts[key][0] += 1
            except Exception as exc:
                tqdm.tqdm.write(f"[OpenAI] {split}: could not read {shard_path}: {exc}")

        all_complete = True
        for key, (cached, total) in [(True, counts[True]), (False, counts[False])]:
            label = "positives" if key else "negatives"
            pct = 100.0 * cached / total if total else 0.0
            tqdm.tqdm.write(
                f"[OpenAI] {split} {label}: {cached}/{total} cached ({pct:.1f}%)"
            )
            if cached < total:
                all_complete = False
        return all_complete

    def on_train_start(self) -> None:
        """Report cache coverage and pre-populate val/test before training.

        Strategy by split and model type:

        - **train (embedding)**: Report coverage only.  Uncached patients are
          fetched on-the-fly in ``forward()``; undersampling in ``training_step``
          ensures only actually-sampled patients trigger API calls.
        - **val / test (embedding)**: Fully populate — these are needed for
          evaluation every epoch.
        - **test (prompt)**: Fully populate — the prompt model skips all
          training batches so only test evaluation matters.

        Uses ``num_workers=0`` to avoid deadlocking against Lightning's
        internal state when spawning DataLoader workers inside a hook.
        """
        from torch.utils.data import DataLoader
        from structured.data import collate_fn as _collate_fn

        dm = self.trainer.datamodule
        openai_type = self.config.model.lm.openai_type

        def _dl(dataset):
            return DataLoader(dataset, batch_size=1, collate_fn=_collate_fn, num_workers=0)

        if openai_type == "prompt":
            eval_splits = [("test", dm.test_dataset)]
            train_datasets = []
        else:
            eval_splits = [("val", dm.val_dataset), ("test", dm.test_dataset)]
            train_datasets = [("train", dm.train_dataset)]

        # Train split: report coverage; uncached patients are fetched on-the-fly.
        for split, dataset in train_datasets:
            tqdm.tqdm.write(f"[OpenAI] Checking train cache coverage…")
            self._cache_coverage(dataset, split)
            tqdm.tqdm.write(
                f"[OpenAI] train: uncached patients will be fetched during training"
            )

        # Eval splits: populate any that are incomplete.
        for split, dataset in eval_splits:
            if self._cache_coverage(dataset, split):
                tqdm.tqdm.write(f"[OpenAI] {split} cache complete, skipping populate_cache")
            else:
                tqdm.tqdm.write(f"[OpenAI] Populating cache for {split} split…")
                self.populate_cache(_dl(dataset))

    def on_train_batch_start(self, batch, batch_idx):
        # Prompt model: inference only, skip all training batches.
        if self.config.model.lm.openai_type == "prompt":
            return -1
        # Embedding model: uncached patients are fetched on-the-fly in forward().
        # training_step filters overrepresented-class patients via class_count
        # before forward() is called, so only actually-sampled patients trigger
        # API calls — the 1:1 ratio is still preserved.

    def collate(self, batch):
        col_batch, labels, transformer_tokens = super().collate(batch)
        if self.config.debug and len(transformer_tokens) > 0:
            self.token_count.append(transformer_tokens[0]["input_ids"].size(-1))

        return col_batch, labels, transformer_tokens

    def forward(self, col_batch, transformer_tokens, logits=False, patient_id=None):
        try:
            output = None
            if patient_id in self.cache_db:
                output = self.cache_db[patient_id]
            else:
                if transformer_tokens[0]["input_ids"].size(-1) == 0:
                    if self.config.model.lm.openai_type == "embedding":
                        output = torch.zeros(1, self.config.model.lm.embed_size).to(self.device)
                    elif self.config.model.lm.openai_type == "prompt":
                        output = [{"token": "Yes", "logprob": -1e10}, {"token": "No", "logprob": -1e10}]
                else:
                    openai_request = {}
                    if self.config.model.lm.openai_type == "embedding":
                        ids = transformer_tokens[0]["input_ids"].cpu().squeeze()
                        # squeeze() collapses [1,1] → scalar; ensure we always have a list.
                        if ids.dim() == 0:
                            ids = ids.unsqueeze(0)
                        openai_request["input"] = ids.tolist()[:self.config.model.lm.max_tokens]
                    elif self.config.model.lm.openai_type == "prompt":
                        prompt_tokens = transformer_tokens[0]["input_ids"].cpu().squeeze().tolist()
                        prompt_msg = self.hf_tokenizer.tokenizer.decode(prompt_tokens)
                        openai_request["messages"] = [
                                {"role": "system", "content": self.config.train.prompt_completion},
                                {"role": "user", "content": prompt_msg}
                        ]
                        openai_request["logprobs"] = True
                        openai_request["top_logprobs"] = 5
                        openai_request["max_tokens"] = self.config.model.lm.get("max_output_tokens", 150)
                    lm_model = self.config.model.lm.get("model", None)
                    if lm_model is not None:
                        openai_request["model"] = lm_model
                    try:
                        raw = self._post_with_retry(openai_request, context=f"patient={patient_id}")
                    except ContentFilteredError:
                        tqdm.tqdm.write(f"[OpenAI] Content filter (input) for patient {patient_id}, using sentinel")
                        raw = None
                    if raw is None:
                        # Input content-filtered — fall through with sentinel value.
                        if self.config.model.lm.openai_type == "embedding":
                            output = [0.0] * self.config.model.lm.embed_size
                        else:
                            output = [{"token": "Yes", "logprob": -1e10},
                                      {"token": "No",  "logprob": -1e10}]
                    elif self.config.model.lm.openai_type == "embedding":
                        output = raw["data"][0]["embedding"]
                    elif self.config.model.lm.openai_type == "prompt":
                        if raw["choices"][0].get("finish_reason") == "content_filter":
                            tqdm.tqdm.write(f"[OpenAI] Content filter (output) for patient {patient_id}, using sentinel")
                            output = [{"token": "Yes", "logprob": -1e10},
                                      {"token": "No",  "logprob": -1e10}]
                        else:
                            try:
                                output = raw["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
                            except (KeyError, IndexError, TypeError) as e:
                                tqdm.tqdm.write(
                                    f"[OpenAI] Unexpected response structure for patient {patient_id} "
                                    f"({type(e).__name__}: {e}), using sentinel. "
                                    f"finish_reason={raw['choices'][0].get('finish_reason')!r} "
                                    f"logprobs={str(raw['choices'][0].get('logprobs'))[:200]}"
                                )
                                output = [{"token": "Yes", "logprob": -1e10},
                                          {"token": "No",  "logprob": -1e10}]
                # Store in memory; flush to disk every n_blocks new entries.
                self.cache_db[patient_id] = output
                self._pending_writes += 1
                if self._pending_writes >= _CACHE_N_BLOCKS:
                    self.flush_cache()  # resets _pending_writes → 0

            if self.config.model.lm.openai_type == "embedding":
                output_tensor = torch.tensor(output).unsqueeze(0).to(self.device)
                linear = self.linear_mods(output_tensor)
            elif self.config.model.lm.openai_type == "prompt":
                # Normalise raw tokens: strip leading/trailing whitespace, punctuation,
                # and tokenizer-prefix characters (space, underscore) then lowercase,
                # so "Yes", " Yes", "_Yes", "YES", "yes." all map to "yes".
                logprobs_sum = defaultdict(float)
                for choice in output:
                    key = choice["token"].strip(" ._.,!?").lower()
                    logprobs_sum[key] += choice["logprob"]
                if "yes" not in logprobs_sum:
                    logprobs_sum["yes"] = -1e10
                if "no" not in logprobs_sum:
                    logprobs_sum["no"] = -1e10
                logprobs = [logprobs_sum["no"], logprobs_sum["yes"]]
                output_tensor = torch.tensor(logprobs).unsqueeze(0).to(self.device)
                probs = torch.nn.functional.softmax(output_tensor)
                linear = self.linear_mods(probs)
            else:
                raise NotImplementedError

            if logits:
                return linear, output_tensor
            return linear
        except Exception as e:
            # Each entry is written atomically on compute; no bulk dump needed.
            if "output" in locals():
                _out_snip = str(locals()['output'])[:500].replace('\n', ' ').replace('\r', '')
                tqdm.tqdm.write(f"[OpenAI] API response: {_out_snip}")
            raise e

    def flush_cache(self) -> None:
        """Flush all in-memory cache entries to block files on disk.

        Called automatically every ``_CACHE_N_BLOCKS`` new entries and at
        epoch end.  Can also be called explicitly (e.g. after evaluation).
        """
        _flush_openai_cache(
            _cache_dir_from_path(self.config.model.lm.cache_db),
            self.cache_db,
        )
        self._pending_writes = 0

    def on_train_epoch_start(self) -> None:
        if self.config.debug:
            print("Starting epoch")

    def on_train_epoch_end(self) -> None:
        if self.config.debug:
            arr = np.array(self.token_count)
            print(f"Mean tokens: {np.mean(arr)}")
            print(f"Max tokens: {np.max(arr)}")
            print(f"Min tokens: {np.min(arr)}")
            print(f"Total tokens: {np.sum(arr)}")

        # Zero out the bias — only for the prompt model, where bias is the sole
        # trainable parameter and is reset each epoch as a regularisation step.
        # The embedding model's projection head has meaningful learned biases
        # that must not be cleared.
        if self.config.model.lm.openai_type == "prompt":
            for param in self.linear_mods.parameters():
                if param.dim() == 1:
                    param.data.zero_()

        # Flush any remaining cached entries to disk.
        self.flush_cache()