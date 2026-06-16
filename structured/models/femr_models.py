# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

from typing import Any

import lightning as pl
import torchmetrics
from femr.models.config import FEMRModelConfig

from Sophia.sophia import SophiaG

from femr.models.transformer import FEMRModel
from femr.models.processor import FEMRBatchProcessor, BatchCreator
from femr.models.tokenizer import FEMRTokenizer
from torch.optim import AdamW
import transformers

import torch.nn as nn
import torch.optim
import torch
import pickle

import polars

from structured.models.utils import to_cuda
from structured.filters import *


import meds as _meds

# Legacy MEDS 0.1.0 birth code → current meds.birth_code ("MEDS_BIRTH")
_LEGACY_BIRTH_CODE = "SNOMED/184099003"


def _flat_to_meds_01_patient(patient_df: polars.DataFrame) -> dict:
    """Convert a flat MEDS 0.4.0 patient DataFrame back to a MEDS 0.1.0-style
    patient dict ({"events": [{"time": ..., "measurements": [{"code": ...}]}]})
    so that FEMRBatchProcessor.convert_patient can consume it.

    Legacy birth code is remapped to meds.birth_code so FEMR can find it.
    """
    timed = patient_df.filter(polars.col("time").is_not_null()).sort("time")
    events = []
    for group in timed.partition_by("time", maintain_order=True):
        time_val = group["time"][0]
        measurements = []
        for row in group.iter_rows(named=True):
            code = row["code"]
            if code == _LEGACY_BIRTH_CODE:
                code = _meds.birth_code
            m = {"code": code}
            if row.get("numeric_value") is not None:
                m["numeric_value"] = row["numeric_value"]
            if row.get("text_value") is not None:
                m["text_value"] = row["text_value"]
            measurements.append(m)
        events.append({"time": time_val, "measurements": measurements})
    patient_id = patient_df["subject_id"][0]
    return {"patient_id": patient_id, "events": events}


class FEMRLightningModule(pl.LightningModule):
    def __init__(self, config: Any):
        super().__init__()
        self.config = config

        # If pretrained_model_name is a .ckpt, use model_class for architecture/tokenizer.
        _pretrained = config.model.get("pretrained_model_name", "")
        _ckpt_path = _pretrained if _pretrained.endswith(".ckpt") else None
        _model_dir = config.model.get("model_class") if _ckpt_path else _pretrained

        if not config.model.get("empty_model", False):
            if config.model.get("new_model_name", "") != "":
                self.tokenizer = FEMRTokenizer.from_pretrained(config.paths.new_model)
            else:
                self.tokenizer = FEMRTokenizer.from_pretrained(_model_dir)
            self.batch_processor = FEMRBatchProcessor(self.tokenizer)
            self.batch_creator = BatchCreator(self.tokenizer)

        if not os.path.exists(config.paths.omop_ontology):
            self.ontology = femr.ontology.Ontology(self.config.paths.omop_concepts)
            with open(config.paths.omop_ontology, "wb") as f:
                pickle.dump(self.ontology, f)
        else:
            with open(config.paths.omop_ontology, "rb") as f:
                self.ontology = pickle.load(f)


        if "pretrained_model_name" in self.config.model:
            if _ckpt_path is not None:
                if _model_dir is None:
                    raise ValueError("model_class is required in config when pretrained_model_name is a .ckpt file")
                self.model_config = FEMRModelConfig.from_pretrained(_model_dir)
                self.model = FEMRModel.from_pretrained(_model_dir, config=self.model_config)
                ckpt = torch.load(_ckpt_path, map_location="cpu", weights_only=False)
                state_dict = {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
                # Expand embedding table before loading if checkpoint was trained with a larger vocabulary
                _embed_key = "transformer.embed.weight"
                if _embed_key in state_dict:
                    ckpt_vocab_size = state_dict[_embed_key].shape[0]
                    if ckpt_vocab_size > self.model.transformer.config.vocab_size:
                        _hidden = self.model.transformer.config.hidden_size
                        new_embed = torch.nn.Embedding(ckpt_vocab_size, _hidden)
                        new_embed.weight.data[:self.model.transformer.config.vocab_size] = self.model.transformer.embed.weight.data
                        self.model.transformer.embed = new_embed
                        self.model.transformer.config.vocab_size = ckpt_vocab_size
                self.model.load_state_dict(state_dict, strict=False)
            else:
                self.model_config = FEMRModelConfig.from_pretrained(self.config.model.pretrained_model_name)
                self.model = FEMRModel.from_pretrained(self.config.model.pretrained_model_name, config=self.model_config)
        elif "model_class" in self.config.model:
            self.model_config = FEMRModelConfig.from_pretrained(self.config.model.model_class)
            self.model = FEMRModel.from_pretrained(self.config.model.model_class)
        elif self.config.model.get("empty_model", False):
            self.model = None
        else:
            raise ValueError("Missing model_class or pretrained_model_name in config")

        self.epoch_count = 0
        self.pretraining_epochs = self.config.model.get("pretraining_epochs", 0)

        self.token_filters = [
            RightCensorTokensFEMRFilter(config),
        ]
        self.valid_patients_filter = ValidPatientMEDSFilter(config, ontology=self.ontology)
        self.synonym_filter = SynonymMEDSFilter(config, ontology=self.ontology)
        # self.null_measurements_filter = NullMeasurementMEDSFilter(config, ontology=self.ontology)
        self.meds_filters = [
            self.valid_patients_filter,
            self.synonym_filter,
            # self.null_measurements_filter,
            # task(name)(config, ontology=self.ontology) for name in
            # self.config.filters.meds_filters
        ]


        self.class_ratio_base = np.array([len(self.valid_patients_filter.control_patients), len(self.valid_patients_filter.cohort_patients)])
        self.num_classes = self.class_ratio_base.size
        self.class_count = np.zeros(self.num_classes)
        self.class_ratio = self.class_ratio_base / self.class_ratio_base.min()
        self.max_sample = self.config.model.get("max_sample", 1)
        if self.max_sample == "None":
            self.max_sample = None
        self.class_sample_weight = self.class_ratio.copy()
        # Replace the maximal class with the max_sample
        if self.max_sample is not None:
            self.class_sample_weight[np.argmax(self.class_sample_weight)] = self.max_sample
        self.class_sample_weight = 1 / self.class_sample_weight

        self.loss = nn.CrossEntropyLoss(
            weight=torch.tensor(self.class_sample_weight).float().to(self.device)
        )

        if self.config.model.get("empty_model", False):
            return

        # Expand the vocab if necessary
        if self.tokenizer.vocab_size > self.model.transformer.config.vocab_size:
            new_embeddings = torch.nn.Embedding(self.tokenizer.vocab_size, self.model.transformer.config.hidden_size)
            new_embeddings.weight.data[:self.model.transformer.config.vocab_size] = self.model.transformer.embed.weight.data
            self.model.transformer.embed = new_embeddings
            self.model.transformer.config.vocab_size = self.tokenizer.vocab_size
            # new_final_layer = torch.nn.Linear(self.model.transformer.config.hidden_size, self.model.task_model.final_layer.out_size)
            # new_final_layer.weight[:self.model.transformer.config.vocab_size] = self.model.task_model.final_layer.weight
            # new_final_layer.bias[:self.model.transformer.config.vocab_size] = self.model.task_model.final_layer.bias
            # self.model.task_model.final_layer = new_final_layer

        # Assume classification for now
        self.head = nn.Linear(self.model.transformer.config.hidden_size, self.class_count.size)
        if self.pretraining_epochs > 0:
            self.lm_head = nn.Linear(self.model.transformer.config.hidden_size, self.tokenizer.vocab_size)
            self.lm_loss = nn.CrossEntropyLoss()
        # Freeze the model to start

        self.validation_auroc = torchmetrics.AUROC(task="binary")
        self.validation_auprc = torchmetrics.AveragePrecision(task="binary")

    def checkpoint_name(self):
        today = datetime.datetime.now().strftime("%Y-%m-%d")
        checkpoint_name = "_".join(
            [str(self.config.checkpoint_name_elements[i]) for i in range(len(self.config.checkpoint_name_elements)) if
             self.config.checkpoint_name_elements[i] is not None])
        nice_name = f"{checkpoint_name}_{today}".replace("/", "_")
        return nice_name

    def forward(self, inputs):
        idx, outputs = self.model(**inputs)

        # Assume classification for now
        outputs = self.head(outputs["representations"][-1])
        return outputs

    def _collate_no_filter(self, batch, labels):
        # col_batch = self.batch_creator.get_batch_data()
        # FEMRBatchProcessor expects MEDS 0.1.0 dict format; convert from flat 0.4.0 DataFrame
        patient_01 = _flat_to_meds_01_patient(batch[0]["patient"])
        inputs_col = self.batch_processor.convert_patient(patient_01, tensor_type="pt")
        # Skip patients that produced no tokens (all codes OOV in FEMR tokenizer)
        col_batch = self.batch_processor.collate([inputs_col])
        if col_batch["batch"]["transformer"]["patient_lengths"].sum() == 0:
            return None, labels
        # fmt = ds.formatting.get_formatter("pt")
        # col_batch = fmt.recursive_tensorize(col_batch)
        # # Add an extra dimension for the batch
        # for key in col_batch:
        #     if isinstance(col_batch[key], torch.Tensor):
        #         col_batch[key] = col_batch[key].unsqueeze(0)
        #     elif isinstance(col_batch[key], dict):
        #         col_batch[key] = {k: v.unsqueeze(0) for k, v in col_batch[key].items()}

        col_batch = to_cuda(col_batch, self.device)
        labels["boolean_value"] = torch.tensor(labels["boolean_value"]).long().to(self.device)

        # If there are too many measurements, keep the last n
        # for filter in self.token_filters:
        #     col_batch = filter.filter(col_batch)

        if self.config.filters.name == "knn-embed":
            tokens = col_batch["batch"]["transformer"]["tokens"]
            target_token = torch.tensor([self.tokenizer.code_lookup["SNOMED/75467001"]])
            target_embed = self.model.transformer.embed(target_token.cuda()).unsqueeze(0)
            # 'M47.10', 'M47.11', 'M47.12', 'M47.13', 'M50.0', '721.1', '722.71'
            # SNOMED/1156963006 (OOV), SNOMED/75467001 (in vocab)
            if True and tokens.shape[1] > self.config.train.skip_above_measurements:
                # Get all embeddings for the tokens
                token_embed = self.model.transformer.embed(tokens)
                # Find the threshold for the similarity
                sim = torch.cosine_similarity(token_embed, target_embed, dim=-1)
                threshold = torch.sort(sim)[0][:, -self.config.train.skip_above_measurements]
                # Cut out tokens that don't meet the threshold
                inclusion = sim > threshold
                for key in col_batch["batch"]["transformer"].keys():
                    if key == "patient_lengths":
                        col_batch["batch"]["transformer"][key] = torch.sum(inclusion, dim=-1).unsqueeze(0)
                    elif key == "label_indices":
                        continue
                    else:
                        col_batch["batch"]["transformer"][key] = col_batch["batch"]["transformer"][key][
                            inclusion].unsqueeze(0)

        return col_batch, labels

    def collate(self, batch):
        # Note: Batch size > 1 does not work with FEMR
        labels = batch[0]["label"]
        # Drop all events before the diagnosis + configured time

        for filter in self.meds_filters:
            batch = filter.filter(batch)
            if batch is None:
                return batch, labels

        return self._collate_no_filter(batch, labels)

    def on_train_start(self) -> None:
        self.epoch_count = 0

    def on_train_epoch_start(self) -> None:
        if self.epoch_count < self.pretraining_epochs:
            for layer in self.model.transformer.layers:
                for param in layer.parameters():
                    param.requires_grad = False

    def on_train_epoch_end(self) -> None:
        # Unfreeze the transformer after the first epoch
        for layer in self.model.transformer.layers:
            for param in layer.parameters():
                param.requires_grad = True
        self.epoch_count += 1

    def training_step(self, batch, batch_idx):
        try:
            # Skip if we have too many of the current class
            if self.epoch_count >= self.pretraining_epochs and self.max_sample is not None:
                if int(batch[0]["label"]["boolean_value"]) == np.argmax(self.class_count):
                    return None
            inputs, labels = self.collate(batch)
            if inputs is None:
                return None

            if self.epoch_count < self.pretraining_epochs:
                tokens = inputs["batch"]["transformer"]["tokens"]
                idx, outputs = self.model(**inputs)
                logits = self.lm_head(outputs["representations"])
                loss = self.lm_loss(logits[..., :-1, :], tokens[..., 1:].squeeze(0))
                if torch.isnan(loss): # 1 length usually
                    return None
                self.log("train/loss", loss,
                         on_step=True,
                         on_epoch=True,
                         prog_bar=True,
                         logger=True,
                         batch_size=self.config.model.batch_size)
                # self.class_count[int(labels["boolean_value"])] += 1 * self.class_sample_weight[
                #     int(labels["boolean_value"])]
            else:
                idx, outputs = self.model(**inputs)
                # Assume classification for now
                outputs = self.head(outputs["representations"][-1])
                loss = self.loss(outputs, labels["boolean_value"])
                self.log("train/loss", loss,
                         on_step=True,
                         on_epoch=True,
                         prog_bar=True,
                         logger=True,
                         batch_size=self.config.model.batch_size)
                if self.max_sample is not None:
                    self.class_count[int(labels["boolean_value"])] += 1 * self.class_sample_weight[
                        int(labels["boolean_value"])]

            # Remove the inputs and outputs from the graph
            return loss
        except torch.cuda.OutOfMemoryError as e:
            logger = self.logger.experiment
            logger.error(f"Out of memory error at batch {batch_idx}")
            return None

    def on_validation_epoch_start(self):
        if self.epoch_count < self.pretraining_epochs:
            return -1
        return None

    def validation_step(self, batch, batch_idx):
        try:
            inputs, labels = self.collate(batch)
            if inputs is None:
                return None
            idx, outputs = self.model(**inputs)

            # Assume classification for now
            outputs = self.head(outputs["representations"][-1])
            loss = self.loss(outputs, labels["boolean_value"])
            self.log("val/loss", loss,
                     on_step=True,
                     on_epoch=True,
                     prog_bar=True,
                     logger=True,
                     batch_size=self.config.model.batch_size)

            outputs_cpu = outputs.cpu()
            labels_cpu = labels["boolean_value"].cpu()
            self.validation_auroc.update(outputs_cpu[-1], labels_cpu)
            self.validation_auprc.update(outputs_cpu[-1], labels_cpu)
            return loss
        except torch.cuda.OutOfMemoryError as e:
            return torch.tensor(0.0).to(self.device)

    def on_validation_epoch_end(self) -> None:
        try:
            self.log("val/auroc", self.validation_auroc.compute(),
                     on_step=False,
                     on_epoch=True,
                     prog_bar=True,
                     logger=True)
            self.log("val/auprc", self.validation_auprc.compute(),
                     on_step=False,
                     on_epoch=True,
                     prog_bar=True,
                     logger=True)
            self.validation_auroc.reset()
            self.validation_auprc.reset()
        except ValueError as e:
            pass

    def test_step(self, batch, batch_idx):
        try:
            inputs, labels = self.collate(batch)
            if inputs is None:
                return None
            idx, outputs = self.model(**inputs)
            
            # Assume classification for now
            outputs = self.head(outputs["representations"][-1])
            loss = self.loss(outputs, labels["boolean_value"])
            self.log("test/loss", loss,
                     on_step=True,
                     on_epoch=True,
                     prog_bar=True,
                     logger=True)

            return loss
        except torch.cuda.OutOfMemoryError as e:
            return torch.tensor(0.0).to(self.device)

    def predict_step(self, *args: Any, logits=True, embeddings=False, **kwargs: Any):
        batch, = args
        inputs, labels = self.collate(batch)
        if inputs is None:
            return None
        idx, outputs = self.model(**inputs)

        # Assume classification for now
        if logits:
            outputs = {"logits": self.head(outputs["representations"][-1]), "representations": outputs["representations"][-1]}
        else:
            outputs = torch.argmax(self.head(outputs["representations"][-1]), dim=1)
        return outputs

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
                        
class HFTransformersCodeLightningModule(pl.LightningModule):
    def __init__(self, config: Any):
        super().__init__()
        self.config = config

        if not os.path.exists(config.paths.omop_ontology):
            self.ontology = femr.ontology.Ontology(self.config.paths.omop_ontology)
            with open(config.paths.omop_ontology, "wb") as f:
                pickle.dump(self.ontology, f)
        else:
            with open(config.paths.omop_ontology, "rb") as f:
                self.ontology = pickle.load(f)

        self.tokenizer = FEMRTokenizer.from_pretrained(self.config.model.pretrained_model_name)
        self.batch_processor = FEMRBatchProcessor(self.tokenizer)
        self.batch_creator = BatchCreator(self.tokenizer)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(self.config.model.pretrained_model_name,
                                                                       torch_dtype=torch.bfloat16, )  # quantization_config=self.bnb_config,)

        self.classes = ["Yes", "No"]
        self.class_count = defaultdict(int)

        self.class_ratio_base = np.array(
            [len(self.valid_patients_filter.control_patients), len(self.valid_patients_filter.cohort_patients)])
        self.class_ratio = self.class_ratio_base / self.class_ratio_base.min()
        self.max_sample = self.config.model.get("max_sample", 1)
        self.class_sample_weight = self.class_ratio.copy()
        # Replace the maximal class with the max_sample
        if self.max_sample is not None:
            self.class_sample_weight[np.argmax(self.class_sample_weight)] = self.max_sample
        self.class_sample_weight = 1 / self.class_sample_weight

        self.loss = nn.CrossEntropyLoss(
            weight=torch.tensor(self.class_sample_weight).float().to(self.device)
        )

        if "max_length" in self.config.model:
            if type(self.config.model.max_length) == int:
                self.max_length = self.model.config.max_length
            elif "zero_shot" in self.config.model.max_length and self.zero_shot:
                self.max_length = self.config.model.max_length["zero_shot"]
            else:
                self.max_length = self.config.model.max_length.fine_tune
        else:
            self.max_length = self.config.model.max_length  # Default to model config

        self.meds_filters = [
            eval(name)(config, ontology=self.ontology) for name in
            self.config.filters.meds_filters
        ]

    def on_train_start(self) -> None:
        print("\n")
        if hasattr(self.model, "print_trainable_parameters"):
            self.model.print_trainable_parameters()

    def forward(self, x):
        return self.model(x)

    def collate(self, batch):
        # Wait until after fork
        if self.tokenizer is None:
            self.tokenizer = FEMRTokenizer.from_pretrained(self.config.model.pretrained_model_name)
            self.batch_processor = FEMRBatchProcessor(self.tokenizer)
            self.batch_creator = BatchCreator(self.tokenizer)
            serialize_filter = eval(self.filters.serialize_filter) if "serialize_filter" in self.config.filters else OntologySerializeMEDSFilter
            self.serialize_filter = serialize_filter(self.config, self.ontology, self.tokenizer, self.max_length)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Note: Batch size > 1 does not work with FEMR
        labels = batch[0]["label"]
        # Drop all events before the diagnosis + configured time

        for filter in self.meds_filters:
            batch = filter.filter(batch)
            if batch is None:
                return batch, labels

        input_codes = self.serialize_filter.filter(batch)

        prompt = self.config.train.prompt.format(input=" ".join(input_codes),
                                                 output=self.classes[labels["boolean_value"]])

        # Tokenize the prompt
        input_tokens = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        label_tokens = input_tokens["input_ids"].clone()

        return input_tokens, label_tokens

    def training_step(self, batch, batch_idx):
        # Skip if we have too many of the current class
        if int(batch[0]["label"]["boolean_value"]) == np.argmax(self.class_count):
            return None
        inputs, labels = self.collate(batch)
        if inputs is None:
            return torch.Tensor([0.0]).to(self.device)  # Bug in skipping?
        outputs = self.model(**inputs, labels=labels)
        if torch.isnan(outputs.loss):
            return None

        self.log("train/loss", outputs.loss,
                 on_step=True,
                 on_epoch=True,
                 prog_bar=True,
                 logger=True,
                 batch_size=self.config.model.batch_size)

        self.class_count[int(batch[0]["label"]["boolean_value"])] += 1
        # Remove the inputs and outputs from the graph
        return outputs.loss

    def validation_step(self, batch, batch_idx):
        try:
            inputs, labels = self.collate(batch)
            if inputs is None:
                return None

            outputs = self.model(**inputs, labels=labels)
            self.log("val/loss", outputs.loss,
                     on_step=True,
                     on_epoch=True,
                     prog_bar=True,
                     logger=True,
                     batch_size=self.config.model.batch_size)

            return outputs.loss
        except torch.cuda.OutOfMemoryError as e:
            logger = self.logger.experiment
            logger.add_text("error", f"Out of memory error at batch {batch_idx}")
            return None

    def test_step(self, batch, batch_idx):
        try:
            inputs, labels = self.collate(batch)
            outputs = self.model(**inputs, labels=labels)

            self.log("test/loss", outputs.loss,
                     on_step=True,
                     on_epoch=True,
                     prog_bar=True,
                     logger=True)

            return outputs.loss
        except torch.cuda.OutOfMemoryError as e:
            logger = self.logger.experiment
            logger.add_text("error", f"Out of memory error at batch {batch_idx}")
            return None

    def predict_step(self, *args: Any, logits=True, **kwargs: Any):
        batch, = args
        inputs, _ = self.collate(batch)
        if inputs is None:
            return None
        lm_outputs: CausalLMOutputWithCrossAttentions = self.model(**inputs, output_hidden_states=True)

        # Assume classification for now
        if logits:
            lm_logits = lm_outputs["logits"]
            # Lookup vocab index for "Yes" and "No"
            idx = [self.tokenizer.convert_tokens_to_ids(x) for x in self.classes]
            lm_logits = lm_logits[:, -1, idx]
            representations = lm_outputs["hidden_states"][-1][0, -1,
                              :]  # Last layer, single batch, last token, all hidden units
            outputs = {"logits": lm_logits, "representations": representations}
        else:
            outputs = None
        return outputs

    def configure_optimizers(self):
        return eval(self.config.model.optimizer.name)(
            self.parameters(),
            lr=self.config.model.optimizer.lr,
            betas=self.config.model.optimizer.betas,
            weight_decay=self.config.model.optimizer.weight_decay,
        )

