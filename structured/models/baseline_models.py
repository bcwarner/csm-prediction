# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

import os
import pickle
import re
from collections import defaultdict
from typing import Any, List, Dict

import meds
import numpy as np
import polars
import torch
from omegaconf import DictConfig
from pyarrow import parquet as pq
# from pyhealth.datasets import SampleBaseDataset

from torch import nn as nn

from structured.models.utils import left_truncate, left_truncate_right_pad, WrapperModel, WrapperOutputs

def _df_to_patient(df: "polars.DataFrame", subject_id: int = 0) -> dict:
    events = []
    for row in df.iter_rows(named=True):
        events.append({
            "time": row["time"],
            "measurements": [{
                "code": row["code"],
                "numeric_value": row.get("numeric_value"),
                "text_value": row.get("text_value"),
                "metadata": None,
            }]
        })
    return {"patient_id": subject_id, "events": events}


# MEDS 0.4.0 birth/death codes
BIRTH_CODE = meds.birth_code  # "MEDS_BIRTH"
DEATH_CODE = meds.death_code  # "MEDS_DEATH"
# Also handle legacy codes for backwards compatibility
LEGACY_BIRTH_CODE = "SNOMED/184099003"
LEGACY_DEATH_CODE = "SNOMED/419620001"


class ClmbrMotorModel(WrapperModel):
    def __init__(self, config: DictConfig, *args, **kwargs):
        from femr.models.transformer import FEMRModel
        from femr.models.config import FEMRModelConfig
        from femr.models.processor import FEMRBatchProcessor, BatchCreator
        from femr.models.tokenizer import FEMRTokenizer

        super().__init__(config)
        # vocab_path = os.path.join()
        # if not os.path.exists(vocab_path):
        #     self.tokenizer = FEMRTokenizer.from_pretrained(vocab_path)
        # else:
        # Get the top 8192 events
        tokens_table: polars.DataFrame = kwargs["token_table"]
        token_dicts = {"vocab": [], "age_stats": None, "is_hierarchical": False}
        for row in tokens_table.top_k(config.model.baseline_vocab_size, by="entropy").iter_rows(named=True):
            if row["measurement_n"] is not None and row["measurement_n"] > 0:
                for i in range(10):
                    token_dicts["vocab"].append(
                        {"type": "numeric",
                         "code_string": row["code"],
                         "val_start": row[f"measurement_decile_{i}"],
                         "val_end": row[f"measurement_decile_{i + 1}"] if i != 9 else torch.inf}
                    )
            else:
                token_dicts["vocab"].append(
                    {"type": "code", "code_string": row["code"]}
                )
        with open(config.paths.code_count_age_path, "rb") as f:
            token_dicts["age_stats"] = pickle.load(f)
            token_dicts["age_stats"] = {k: 365 * 24 * 60 * 60 * v for k, v in token_dicts["age_stats"].items()}

        self.tokenizer = FEMRTokenizer(token_dicts)

        self.batch_processor = FEMRBatchProcessor(self.tokenizer)
        self.batch_creator = BatchCreator(self.tokenizer)

        self.femr_model_config = FEMRModelConfig({"vocab_size": self.tokenizer.vocab_size, **self.config.model.model_config})
        self.model = FEMRModel(self.femr_model_config)
        self.mode = kwargs.get("task", "pretrain")
        self.final_hidden_size = self.femr_model_config.transformer_config.hidden_size

        if self.mode == "pretrain":
            self.lm_head = nn.Linear(self.femr_model_config.transformer_config.hidden_size, self.tokenizer.vocab_size)
        else:
            raise ValueError("Invalid task")

    def collate(self, batch):
        patient_df = batch[0]["patient"]
        if patient_df is None or len(patient_df) == 0:
            return None, 0
        subject = _df_to_patient(patient_df, subject_id=batch[0].get("subject_id", 0))
        inputs_col = self.batch_processor.convert_patient(subject, tensor_type="pt")
        col_batch = self.batch_processor.collate([inputs_col])
        token_count = len(col_batch["batch"]["transformer"]["tokens"][0]) - 1
        if token_count <= 0:
            return None, 0
        return col_batch, token_count

    def forward(self, inputs):
        tokens = inputs["batch"]["transformer"]["tokens"]
        _, outputs = self.model(**inputs)

        if self.mode == "pretrain":
            logits = self.lm_head(outputs["representations"])
            loss = self.loss(logits[..., :-1, :], tokens[..., 1:].squeeze(0))
            return WrapperOutputs(
                loss=loss,
                logits=logits,
                final_hidden_state=outputs["representations"]
            )
        else:
            raise NotImplementedError("Only pretrain task is implemented")

class EHRMambaModel(WrapperModel):
    def __init__(self, config: DictConfig, *args, **kwargs):
        from baselines.odyssey.odyssey.models.ehr_mamba.model import MambaPretrain

        super().__init__(config)
        self.token_map = kwargs["token_map"]
        self.model = MambaPretrain(len(self.token_map), **self.config.model.model_config).to("cuda")
        self.final_hidden_size = self.model.config.hidden_size

    def collate(self, batch):
        output = {
            "concept_ids": [],
            "type_ids": [],
            "time_stamps": [],
            "ages": [],
            "visit_orders": [],
            "visit_segments": []
        }
        max_len = 0
        token_count = 0 # concept_ids only
        for batch_idx, example in enumerate(batch):
            concept_ids, type_ids, time_stamps, ages, visit_orders, visit_segments = [], [], [], [], [], []

            birth_date = None
            visit_counter = 0
            cur_day = None

            # MEDS 0.4.0: patient data is a flat polars DataFrame
            patient_data = example["patient"]

            # Find the birth date from flat rows
            for row in patient_data.iter_rows(named=True):
                if row["code"] in (BIRTH_CODE, LEGACY_BIRTH_CODE):
                    birth_date = row["time"]
                    break

            def type_id_conv(code):
                if "SNOMED" in code:
                    return 1
                elif "RxNorm" in code:
                    return 2
                elif "LOINC" in code:
                    return 3
                return 0

            # MEDS 0.4.0: Iterate over flat rows
            for row in patient_data.iter_rows(named=True):
                code = row["code"]
                time = row["time"]

                concept_ids.append(self.token_map.get(code, self.token_map["<unk>"]))
                type_ids.append(type_id_conv(code))

                if time is not None:
                    ages.append((time - birth_date).days / 365 if birth_date else 0)
                    time_stamps.append(time)
                else:
                    time_stamps.append(time_stamps[-1] if len(time_stamps) > 0 else birth_date)
                    ages.append(ages[-1] if len(ages) > 0 else 0)

                # Track visits by day changes (replaces event-based grouping)
                row_day = time.date() if time is not None else cur_day
                if cur_day is None or row_day != cur_day:
                    if cur_day is not None:
                        visit_counter = min(visit_counter + 1, self.model.max_num_visits - 1)
                    cur_day = row_day

                visit_orders.append(visit_counter)
                visit_segments.append(visit_counter % 2)

            # Convert time_stamps to deltas
            time_stamps = [0] + [(t2 - t1).days / 7 for t1, t2 in zip(time_stamps, time_stamps[1:])]
            output["concept_ids"].append(torch.LongTensor(concept_ids))
            output["type_ids"].append(torch.LongTensor(type_ids))
            output["time_stamps"].append(torch.FloatTensor(time_stamps))
            output["ages"].append(torch.FloatTensor(ages))
            output["visit_orders"].append(torch.LongTensor(visit_orders))
            output["visit_segments"].append(torch.LongTensor(visit_segments))
            max_len = max(max_len, len(concept_ids))
            token_count += min(len(concept_ids), self.config.model.max_position_embeddings)

        output = left_truncate_right_pad(output, self.config.model.max_position_embeddings)

        return output, token_count


    def forward(self, inputs):
        # inputs = left_truncate(inputs, self.model.config.max_position_embeddings)
        #input_vals = [x.unsqueeze(0) for x in inputs.values()]
        outputs = self.model([x for x in inputs.values()], labels=inputs["concept_ids"], output_hidden_states=True)
        return WrapperOutputs(
            loss=outputs["loss"],
            logits=outputs["logits"],
            final_hidden_state=outputs["hidden_states"][-1]
        )

def _pad_to_max_pos(output: dict, max_pos: int) -> dict:
    """Stack a batch of already-truncated 1D tensors into (batch, max_pos), zero-padding short sequences."""
    result = {}
    for k, seqs in output.items():
        batch = torch.zeros(len(seqs), max_pos, dtype=seqs[0].dtype)
        for i, seq in enumerate(seqs):
            batch[i, :len(seq)] = seq
        result[k] = batch
    return result


class CEHRBERTModel(WrapperModel):
    def __init__(self, config: DictConfig, *args, **kwargs):
        from baselines.cehrbert.src.cehrbert.models.hf_models.hf_cehrbert import CehrBertForPreTraining, CehrBertConfig

        super().__init__(config)
        self.token_map = kwargs["token_map"]
        config.model.model_config.vocab_size = len(self.token_map)
        model_config = CehrBertConfig(**config.model.model_config)
        self.model = CehrBertForPreTraining(model_config)
        self.final_hidden_size = model_config.hidden_size
        self._unk_id = self.token_map.get("<unk>", 0)
        self._token_map_keys = polars.Series(list(self.token_map.keys()))
        self._token_map_vals = polars.Series(list(self.token_map.values()), dtype=polars.Int64)


    def collate(self, batch):
        output = {
            "input_ids": [],
            "ages": [],
            "dates": [],
            "visit_concept_orders": [],
            "visit_segments": [],
            "concept_values": [],
            "concept_value_masks": [],
            "attention_mask": []
        }
        max_len = 0
        token_count = 0
        max_pos = self.model.config.max_position_embeddings

        for example in batch:
            patient_data = example["patient"]

            # Fix 1: single vectorized scan for birth date
            birth_rows = patient_data.filter(polars.col("code").is_in([BIRTH_CODE, LEGACY_BIRTH_CODE]))
            birth_date = birth_rows["time"][0] if len(birth_rows) > 0 else None

            # Fix 2: vectorized token lookup on full sequence (OOV must be resolved before truncation)
            concept_ids_series = patient_data["code"].replace_strict(
                self._token_map_keys, self._token_map_vals, default=self._unk_id
            )

            # Truncate to last max_pos rows so all subsequent Polars ops are bounded
            patient_data = patient_data.tail(max_pos)
            concept_ids = concept_ids_series.tail(max_pos).to_list()

            # Build all time-derived columns in one Polars pass on the truncated data
            times = patient_data["time"].forward_fill()
            dates_trunc = times.dt.truncate("1d")
            day_changed = (dates_trunc != dates_trunc.shift(1)).fill_null(False)
            visit_order_series = day_changed.cast(polars.Int32).cum_sum()

            derived = polars.DataFrame({
                "week_diff": (times.diff().dt.total_days().fill_null(0) // 7).cast(polars.Int64),
                "visit_order": visit_order_series,
                "visit_segment": (visit_order_series % 2).cast(polars.Int32),
            })
            if birth_date is not None:
                derived = derived.with_columns(
                    ((times - birth_date).dt.total_days() / 365).fill_null(0).alias("age")
                )
                ages = derived["age"].to_list()
            else:
                ages = [0.0] * len(patient_data)

            week_diffs = derived["week_diff"].to_list()
            week_diffs[0] = 0
            visit_orders   = derived["visit_order"].to_list()
            visit_segments = derived["visit_segment"].to_list()

            seq_len = len(concept_ids)  # guaranteed ≤ max_pos after tail()
            concept_values = torch.zeros(seq_len)

            output["input_ids"].append(torch.LongTensor(concept_ids))
            output["ages"].append(torch.FloatTensor(ages))
            output["dates"].append(torch.LongTensor(week_diffs))
            output["visit_concept_orders"].append(torch.LongTensor(visit_orders))
            output["visit_segments"].append(torch.LongTensor(visit_segments))
            output["concept_values"].append(concept_values)
            output["concept_value_masks"].append(torch.ones_like(concept_values))
            output["attention_mask"].append(torch.ones(seq_len, dtype=torch.long))
            max_len = max(max_len, seq_len)
            token_count += seq_len

        output = _pad_to_max_pos(output, max_pos)

        return output, token_count

    def forward(self, batch):
        outputs = self.model(**batch, labels=batch["input_ids"])
        return outputs

class CoreBEHRTModel(WrapperModel):
    def __init__(self, config: Any, *args, **kwargs):
        from baselines.EHR.corebehrt.modules.model.model import CorebehrtForPretraining
        from transformers import ModernBertConfig

        super().__init__(config)
        self.config = config
        self.token_map = kwargs["token_map"]
        self.config.model.model_config.vocab_size = len(self.token_map)
        self.behrt_config = ModernBertConfig(**self.config.model.model_config)
        self.model = CorebehrtForPretraining(self.behrt_config)

        self.final_hidden_size = self.behrt_config.hidden_size
        self.use_freq_norm_loss = config.model.get("freq_norm_loss", False)
        self.token_frequency = None  # set by WrapperPretrainingLightningModule when use_freq_norm_loss=True
        self._unk_id = self.token_map.get("<unk>", 0)
        self._token_map_keys = polars.Series(list(self.token_map.keys()))
        self._token_map_vals = polars.Series(list(self.token_map.values()), dtype=polars.Int64)

    def collate(self, batch):
        output = {
            "concept": [],
            "age": [],
            "segment": [],
            "abspos": [],
        }
        max_len = 0
        token_count = 0
        max_pos = self.model.config.max_position_embeddings

        for example in batch:
            patient_data = example["patient"]

            birth_rows = patient_data.filter(polars.col("code").is_in([BIRTH_CODE, LEGACY_BIRTH_CODE]))
            birth_date = birth_rows["time"][0] if len(birth_rows) > 0 else None

            # Token lookup on full sequence, then truncate both together
            concept_ids_series = patient_data["code"].replace_strict(
                self._token_map_keys, self._token_map_vals, default=self._unk_id
            )
            patient_data = patient_data.tail(max_pos)
            concept_ids = concept_ids_series.tail(max_pos).to_list()

            # All derived columns in one Polars pass on the truncated data
            times = patient_data["time"].forward_fill()
            dates_trunc = times.dt.truncate("1d")
            day_changed = (dates_trunc != dates_trunc.shift(1)).fill_null(False)
            derived = polars.DataFrame({
                "segment": (day_changed.cast(polars.Int32).cum_sum() % 2).cast(polars.Int32),
            })
            if birth_date is not None:
                derived = derived.with_columns(
                    ((times - birth_date).dt.total_days() / 365).fill_null(0).alias("age")
                )
                ages = derived["age"].to_list()
            else:
                ages = [0.0] * len(patient_data)
            visit_segments = derived["segment"].to_list()

            seq_len = len(concept_ids)
            output["concept"].append(torch.LongTensor(concept_ids))
            output["age"].append(torch.FloatTensor(ages))
            output["segment"].append(torch.LongTensor(visit_segments))
            output["abspos"].append(torch.arange(seq_len).long())
            max_len = max(max_len, seq_len)
            token_count += seq_len

        output = _pad_to_max_pos(output, max_pos)
        return output, token_count

    def forward(self, batch):
        outputs = self.model({**batch, "target": batch["concept"]})

        if (
            self.use_freq_norm_loss
            and self.token_frequency is not None
            and hasattr(outputs, "labels")
            and outputs.labels is not None
        ):
            labels = outputs.labels.view(-1)
            logits = outputs.logits
            freq = self.token_frequency.to(logits.device)
            per_token_loss = torch.nn.functional.cross_entropy(
                logits.view(-1, self.model.config.vocab_size),
                labels,
                reduction="none",
            )
            unigram_prob = freq / freq.sum()
            surprisal = -torch.log(unigram_prob.clamp(min=1e-9))
            label_surprisal = surprisal[labels].clamp(min=1e-9)
            outputs.loss = (per_token_loss / label_surprisal).mean()

        return outputs

class CoreBEHRTMedTokModel(WrapperModel):
    def __init__(self, config: Any, *args, **kwargs):
        from baselines.EHR.corebehrt.modules.model.model import CorebehrtForPretraining
        from transformers import ModernBertConfig
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.model.pretrained_tokenizer_name)

        super().__init__(config)
        self.config = config
        self.config.model.model_config.vocab_size = len(self.tokenizer)
        self.behrt_config = ModernBertConfig(**self.config.model.model_config)
        self.model = CorebehrtForPretraining(self.behrt_config)

        self.final_hidden_size = self.behrt_config.hidden_size

    def collate(self, batch):
        output = {
            "concept": [],
            "age": [],
            "segment": [],
            "abspos": [],
        }
        max_len = 0
        token_count = 0 # concept_ids only
        for example in batch:
            concept_ids, ages, visit_segments = [], [], []
            birth_date = None
            visit_counter = 0
            cur_day = None

            # MEDS 0.4.0: patient data is a flat polars DataFrame
            patient_data = example["patient"]

            # Find the birth date from flat rows
            for row in patient_data.iter_rows(named=True):
                if row["code"] in (BIRTH_CODE, LEGACY_BIRTH_CODE):
                    birth_date = row["time"]
                    break

            # MEDS 0.4.0: Iterate over flat rows
            for row in patient_data.iter_rows(named=True):
                code = row["code"]
                time = row["time"]

                concept_ids.append(self.tokenizer.encode(code))

                if time is not None:
                    ages.append((time - birth_date).days / 365 if birth_date else 0)
                else:
                    ages.append(ages[-1] if len(ages) > 0 else 0)

                # Track visits by day changes (replaces event-based grouping)
                row_day = time.date() if time is not None else cur_day
                if cur_day is None or row_day != cur_day:
                    if cur_day is not None:
                        visit_counter += 1
                    cur_day = row_day

                visit_segments.append(visit_counter % 2)

            output["concept"].append(torch.LongTensor(concept_ids))
            output["age"].append(torch.FloatTensor(ages))
            output["segment"].append(torch.LongTensor(visit_segments))
            output["abspos"].append(torch.arange(len(concept_ids)).long())
            max_len = max(max_len, len(concept_ids))
            token_count += min(len(concept_ids), self.model.config.max_position_embeddings)

        output = left_truncate_right_pad(output, self.model.config.max_position_embeddings)
        return output, token_count

    def forward(self, batch):
        batch = left_truncate(batch, self.model.config.max_position_embeddings)
        outputs = self.model({**batch, "target": batch["concept"]})
        return outputs

class GenHPFModel(WrapperModel):
    def __init__(self, config: DictConfig, *args, **kwargs):
        from baselines.GenHPF.src.genhpf.models.genhpf import GenHPF, GenHPFConfig
        #from baselines.GenHPF.src.genhpf.models.genhpf_mlm import GenHPFMLM, GenHPFMLMConfig
        from transformers import AutoTokenizer


        super().__init__(config, *args, **kwargs)
        # Model config requirements:
        # structure = hi
        # embed_dim
        # n_heads
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        self.token_map = kwargs["token_map"]
        self.tokenizer = AutoTokenizer.from_pretrained(config.model.pretrained_tokenizer_name)
        self.config.model.model_config.vocab_size = self.tokenizer.vocab_size
        self.model_config = GenHPFConfig(**self.config.model.model_config)
        self.model = GenHPF(self.model_config)
        self.lm_head = nn.Linear(self.model_config.encoder_embed_dim, len(self.token_map))

        # For tokenization
        # Steps:
        # Add unseen events to
        # self.event_to_tokens = {}
        # self.events_to

        self.tokenized_events = {}
        self.tokenized_event_length = {}
        self._prewarm_tokenizer_cache()

    def _prewarm_tokenizer_cache(self):
        """Batch-tokenize all OMOP code descriptions once at startup.

        The HF fast tokenizer is dramatically faster in batch mode than when
        called one string at a time.  Pre-warming eliminates all per-step
        tokenizer calls during training (every collate() call hits the dict
        cache instead of the tokenizer).
        Cache values are 1-D [encoder_max_seq_len] int tensors.
        """
        desc_map = self.ontology.description_map
        # Build deduplicated list of event strings (same format as meds_to_remed_unit)
        events = []
        for code, desc in desc_map.items():
            col_event = desc.replace(".", "") if desc else str(code)
            event = "code " + col_event
            if event not in self.tokenized_events:
                events.append(event)

        CHUNK = 1024
        for i in range(0, len(events), CHUNK):
            chunk = events[i : i + CHUNK]
            tokenized = self.tokenizer(
                chunk,
                add_special_tokens=True,
                padding="max_length",
                max_length=self.model_config.encoder_max_seq_len,
                truncation=True,
                return_tensors="pt",
                return_token_type_ids=False,
                return_attention_mask=True,
            )
            for j, key in enumerate(chunk):
                # Store 1-D tensors — collate() appends them directly without [0, :]
                self.tokenized_events[key] = tokenized["input_ids"][j]
                self.tokenized_event_length[key] = tokenized["attention_mask"][j].sum()

    # Adapted from the GenHPF repo
    # License: MIT License
    # Copyright (c) 2022 hoon9405
    def meds_to_remed_unit(self, row, codes_metadata: Dict[str, str]):
        """

        :param row:
        :param column_name_idcs: Ordering of columns in row (includes "subject_id", "cohort_end", "cohort_label", "time", "code", "numeric_value")
        :param rest_of_columns: Columns not in the above
        :param codes_metadata: Maps codes to descriptions
        :param d_items: None (MIMIC)
        :param d_labitems: None (MIMIC)
        :param code_matching_pattern:
        :return:
        """
        from bisect import bisect_left, bisect_right
        rest_of_columns = ["datetime_value", "boolean_value", "string_value", "text_value", "value_as_number"]
        def find_boundary_between(tuples_list, start, end):
            starts = [s for s, e in tuples_list]
            ends = [e for s, e in tuples_list]

            start_index = bisect_left(starts, start)
            end_index = bisect_right(ends, end)
            assert start_index < end_index

            return start_index, end_index

        events = []
        digit_offsets = []
        col_name_offsets = []
        for event_index in range(1): #len(row[column_name_idcs["code"]])): # Iterates over the range of events.
            event = ""
            digit_offset = []
            col_name_offset = []
            for col_name in ["code"]: #, "numeric_value"]: # + rest_of_columns:
                # do not process something like "icustay_id" or "hadm_id"
                if "id" in col_name:
                    continue

                col_event = row[col_name] #[event_index]
                if col_event is not None:
                    col_event = str(col_event)
                    if col_name == "code":
                        if col_event in codes_metadata and codes_metadata[col_event] != "":
                            col_event = codes_metadata[col_event].replace(".", "") # Causes errors if periods not removed
                        else: # Equivalent to just the code, d_items/d_labitems are not used
                            pass
                            # do_break = False
                            # items = col_event.split("//")
                            # is_code = [bool(code_matching_pattern.fullmatch(item)) for item in items]
                            # if True in is_code:
                                # if d_items is not None and d_labitems is not None:
                                #     code_idx = is_code.index(True)
                                #     code = items[code_idx]
                                #
                                #     if code in d_items:
                                #         desc = d_items[code]
                                #     elif code in d_labitems:
                                #         desc = d_labitems[code]
                                #     else:
                                #         do_break = True
                                #
                                #     if not do_break:
                                #         items[code_idx] = desc
                                #         col_event = "//".join(items)
                                # else:
                                #     do_break = True

                            # if do_break and col_event not in warned_codes:
                            #     warned_codes.append(col_event)
                            #     logger.warning(
                            #         "The dataset contains some codes that are not specified in "
                            #         "the codes metadata, which may not be intended. Note that we "
                            #         f"process this code as it is for now: {col_event}."
                            #     )
                    else:
                        col_event = re.sub(
                            r"\d*\.\d+",
                            lambda x: str(round(float(x.group(0)), 4)),
                            col_event,
                        )
                        event_offset = len(event) + len(col_name) + 1
                        digit_offset_tmp = [
                            g.span() for g in re.finditer(r"([0-9]+([.][0-9]*)?|[0-9]+|\.+)", col_event)
                        ]

                        internal_offset = 0
                        for start, end in digit_offset_tmp:
                            digit_offset.append(
                                (
                                    event_offset + start + internal_offset,
                                    event_offset + end + (end - start) * 2 + internal_offset,
                                )
                            )
                            internal_offset += (end - start) * 2

                        col_event = re.sub(r"([0-9\.])", r" \1 ", col_event)

                    col_name_offset.append((len(event), len(event) + len(col_name)))
                    event += " " + col_name + " " + col_event
            if len(event) > 0:
                events.append(event[1:])
                digit_offsets.append(digit_offset)
                col_name_offsets.append(col_name_offset)

        for event in events:
            if event in self.tokenized_events:
                input_ids = self.tokenized_events[event]
            else:
                # Fallback for codes absent from the ontology at init time
                tokenized_events = self.tokenizer(
                    event,
                    add_special_tokens=True,
                    padding="max_length",
                    max_length=self.model_config.encoder_max_seq_len,
                    truncation=True,
                    return_tensors="pt",
                    return_token_type_ids=False,
                    return_attention_mask=True,
                )
                input_ids = tokenized_events["input_ids"][0]  # 1-D [seq_len]
                self.tokenized_events[event] = input_ids
                self.tokenized_event_length[event] = tokenized_events["attention_mask"][0].sum()


        # dpe_ids = np.zeros(input_ids.shape, dtype=int)
        # for i, digit_offset in enumerate(digit_offsets):
        #     for start, end in digit_offset:
        #         start_index, end_index = find_boundary_between(
        #             tokenized_events_offsets[i][: lengths_before_padding[i] - 1],
        #             start,
        #             end,
        #         )
        #         # define dpe ids for digits found
        #         num_digits = end_index - start_index
        #         # 119: token id for "."
        #         num_decimal_points = (input_ids[i][start_index:end_index] == 119).sum()
        #
        #         # integer without decimal point
        #         # e.g., for "1 2 3 4 5", assign [10, 9, 8, 7, 6]
        #         if num_decimal_points == 0:
        #             dpe_ids[i][start_index:end_index] = list(range(num_digits + 5, 5, -1))
        #         # floats
        #         # e.g., for "1 2 3 4 5 . 6 7 8 9", assign [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
        #         elif num_decimal_points == 1:
        #             num_decimals = (
        #                 num_digits
        #                 - np.where(input_ids[i][start_index:end_index] == 119)[0][0]  # 119: token id for "."
        #             )
        #             dpe_ids[i][start_index:end_index] = list(
        #                 range(num_digits + 5 - num_decimals, 5 - num_decimals, -1)
        #             )
        #         # 1 > decimal points where we cannot define dpe ids
        #         else:
        #             continue
        # # define type ids
        # # for column names: 2
        # # for column values (contents): 3
        # # for CLS tokens: 5
        # # for SEP tokens: 6
        # type_ids = np.zeros(input_ids.shape, dtype=int)
        # type_ids[:, 0] = 5  # CLS tokens
        # for i, col_name_offset in enumerate(col_name_offsets):
        #     type_ids[i][lengths_before_padding[i] - 1] = 6  # SEP tokens
        #     # fill with type ids for column values
        #     type_ids[i][1 : lengths_before_padding[i] - 1] = 3
        #     for start, end in col_name_offset:
        #         start_index, end_index = find_boundary_between(
        #             tokenized_events_offsets[i][1 : lengths_before_padding[i] - 1],
        #             start,
        #             end,
        #         )
        #         # the first offset is always (0, 0) for CLS token, so we adjust it
        #         start_index += 1
        #         end_index += 1
        #         # finally replace with type ids for column names
        #         type_ids[i][start_index:end_index] = 2

        #return np.stack([input_ids, type_ids, dpe_ids], axis=1).astype(np.uint16)
        type_ids = None
        dpe_ids = None

        return input_ids, type_ids, dpe_ids

    def collate(self, batch):
        output = defaultdict(list)

        total_tokens = 0
        for example in batch:
            concept_ids, input_ids, type_ids, dpe_ids = [], [], [], []

            # MEDS 0.4.0: patient data is a flat polars DataFrame
            patient_data = example["patient"]

            # Limit to maximum possible rows (replaces event-based limiting)
            rows = list(patient_data.iter_rows(named=True))[-self.model.cfg.encoder_max_seq_len:]

            for row in rows:
                code = row["code"]

                # meds_to_remed_unit expects a dict with "code" key - flat rows work directly
                input_id_res, type_id_res, dpe_id_res = self.meds_to_remed_unit(row, self.ontology.description_map)
                concept_ids.append(self.token_map.get(code, self.token_map["<unk>"]))
                input_ids.append(input_id_res)
                type_ids.append(type_id_res)
                dpe_ids.append(dpe_id_res)
                total_tokens += len(input_id_res)

            output["concept_ids"].append(torch.LongTensor(concept_ids))
            output["input_ids"].append(torch.stack(input_ids))

        output_cor = left_truncate_right_pad(output, self.model.cfg.encoder_max_seq_len)
        return output_cor, total_tokens

    def forward(self, batch):
        batch_in = batch.copy()
        del batch_in["concept_ids"]
        outputs, _ = self.model(**batch_in)
        logits = torch.nan_to_num(self.lm_head(outputs), -100)
        loss = self.loss(logits.transpose(1, 2), batch["concept_ids"])
        return WrapperOutputs(
            loss=loss,
            logits=logits.transpose(1, 2),
        )

class EthosModel(WrapperModel):
    def __init__(self, config: DictConfig, *args, **kwargs):
        from baselines.ethospaper.ethos.model import Ethos, ModelConfig
        from baselines.ethospaper.ethos.tokenize.special_tokens import SpecialToken

        super().__init__(config)
        self.token_map = kwargs["token_map"]

        # ETHOS reserves the first len(SpecialToken.ALL) indices for its special tokens
        # (13 separators, TIMELINE_END, DEATH, 21 age-year bins, 10 decile bins = 46 total).
        # We shift all token_map codes up by that offset so the two spaces don't collide.
        self.n_special = len(SpecialToken.ALL)  # 46

        # Build the combined string→index map used in collate()
        self.ethos_stoi = {t: i for i, t in enumerate(SpecialToken.ALL)}
        for code, orig_idx in self.token_map.items():
            self.ethos_stoi[code] = self.n_special + orig_idx
        self._unk_idx = self.n_special + self.token_map.get("<unk>", 0)

        # Cache frequently used special-token indices and arrays
        self._timeline_end_idx = self.ethos_stoi[SpecialToken.TIMELINE_END]
        self._sep_sizes = SpecialToken.SEPARATOR_SIZES          # (13,) float array, in years
        self._longest_sep_dur = float(SpecialToken.SEPARATOR_SIZES[-1])
        self._n_separators = len(SpecialToken.SEPARATOR_NAMES)  # 13
        self._age_to_year_token = SpecialToken.age_to_year_token  # static method

        model_config = ModelConfig(
            vocab_size=self.n_special + len(self.token_map),
            **config.model.model_config
        )
        self.model = Ethos(model_config)
        self.final_hidden_size = model_config.n_embd
        self._last_hidden_state = None

        def _capture_hook(module, input, output):
            self._last_hidden_state = output

        self.model.transformer.ln_f.register_forward_hook(_capture_hook)

    def _encode(self, code: str) -> int:
        return self.ethos_stoi.get(code, self._unk_idx)

    def collate(self, batch):
        block_size = self.model.config.block_size
        output = {"input_ids": [], "targets": []}
        token_count = 0

        for example in batch:
            patient_data = example["patient"]
            rows = list(patient_data.iter_rows(named=True))

            # Locate birth date for age computations
            birth_date = None
            for row in rows:
                if row["code"] in (BIRTH_CODE, LEGACY_BIRTH_CODE):
                    birth_date = row["time"]
                    break

            # Keep only timed, non-birth rows; sort chronologically
            event_rows = sorted(
                (r for r in rows if r["time"] is not None and r["code"] not in (BIRTH_CODE, LEGACY_BIRTH_CODE)),
                key=lambda r: r["time"],
            )

            if not event_rows:
                concept_ids = torch.tensor([self._timeline_end_idx], dtype=torch.long)
                output["input_ids"].append(concept_ids[:1])
                output["targets"].append(torch.full((1,), -1, dtype=torch.long))
                continue

            # Build age + calendar-year context tokens (prepended, matching TimelineDataset)
            context = []
            if birth_date is not None:
                first_time = event_rows[0]["time"]
                age_years = max(0.0, (first_time - birth_date).total_seconds() / (365.25 * 24 * 3600))
                context.append(self.ethos_stoi.get(self._age_to_year_token(age_years), self._unk_idx))
                cal_year_offset = max(0.0, float(first_time.year - 1970))
                context.append(self.ethos_stoi.get(self._age_to_year_token(cal_year_offset), self._unk_idx))

            # Map MEDS codes → ETHOS indices
            times = [r["time"] for r in event_rows]
            code_tokens = [self._encode(r["code"]) for r in event_rows]

            # Time deltas in years between consecutive events
            if birth_date is not None:
                ages = [(t - birth_date).total_seconds() / (365.25 * 24 * 3600) for t in times]
                deltas = [ages[i + 1] - ages[i] for i in range(len(ages) - 1)]
            else:
                deltas = [(times[i + 1] - times[i]).total_seconds() / (365.25 * 24 * 3600)
                          for i in range(len(times) - 1)]

            # Bin deltas → ETHOS separator indices (mirrors SeparatorInjector logic)
            binned = np.digitize(deltas, self._sep_sizes) if deltas else []

            # Interleave: event, separator, event, separator, ..., TIMELINE_END
            seq = list(context)
            for i, code_tok in enumerate(code_tokens):
                seq.append(code_tok)
                token_count += 1
                if i < len(deltas):
                    b = int(binned[i])
                    if b == 0:
                        pass  # gap < 5 min → no separator
                    elif b < self._n_separators:
                        seq.append(b - 1)  # separator index 0–11
                    else:
                        # Longest separator (_=6mt), repeated for very large gaps
                        n = max(1, round(deltas[i] / self._longest_sep_dur))
                        seq.extend([self._n_separators - 1] * n)
            seq.append(self._timeline_end_idx)

            concept_ids = torch.tensor(seq, dtype=torch.long)

            # Truncate to block_size+1 (we'll split into input/target of length block_size)
            if len(concept_ids) > block_size + 1:
                concept_ids = concept_ids[-(block_size + 1):]
            if len(concept_ids) < 2:
                concept_ids = torch.cat([torch.zeros(1, dtype=torch.long), concept_ids])

            output["input_ids"].append(concept_ids[:-1])
            output["targets"].append(concept_ids[1:])

        # Left-pad inputs with 0, targets with -1 (ignored by cross_entropy)
        max_len = max(len(x) for x in output["input_ids"])
        padded_inputs = torch.zeros(len(batch), max_len, dtype=torch.long)
        padded_targets = torch.full((len(batch), max_len), -1, dtype=torch.long)
        for i, (inp, tgt) in enumerate(zip(output["input_ids"], output["targets"])):
            padded_inputs[i, -len(inp):] = inp
            padded_targets[i, -len(tgt):] = tgt

        return {"input_ids": padded_inputs, "targets": padded_targets}, token_count

    def forward(self, inputs):
        logits, loss = self.model(inputs["input_ids"], targets=inputs["targets"])
        return WrapperOutputs(
            loss=loss,
            logits=logits,
            final_hidden_state=self._last_hidden_state,
        )


class CountBasedFF(WrapperModel):
    def __init__(self, config, **kwargs):
        super().__init__(config)
        self.token_map = kwargs["token_map"]
        self.vocab_size = len(self.token_map)
        self.hidden_size = config.model.model_config.hidden_size
        self.count_layer = nn.Linear(self.vocab_size, self.hidden_size)
        self.ff = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
        )
        self.final_hidden_size = self.hidden_size
        self.count_head = nn.Linear(self.hidden_size, self.vocab_size)
        self.loss = nn.MSELoss()

    def collate(self, batch):
        unk_token = self.token_map["<unk>"]
        output = defaultdict(list)
        token_count = 0
        for example in batch:
            token_counts = defaultdict(int)

            # MEDS 0.4.0: patient data is a flat polars DataFrame
            patient_data = example["patient"]

            for row in patient_data.iter_rows(named=True):
                code = row["code"]
                token_counts[self.token_map.get(code, unk_token)] += 1
                token_count += 1

            output["input_ids"].append(
                torch.FloatTensor(
                    [token_counts.get(i, 0) for i in range(self.vocab_size)]
                )
            )
        output["input_ids"] = torch.stack(output["input_ids"])
        return output, token_count

    def forward(self, batch):
        # Count up tokens:
        hidden = self.count_layer(batch["input_ids"])
        ff_hidden = self.ff(hidden)
        count_head = self.count_head(ff_hidden)
        loss = self.loss(count_head, batch["input_ids"])
        return WrapperOutputs(
            loss=loss,
            logits=ff_hidden,
        )

# class PyHealthWrapperDataset(SampleBaseDataset):
#     def __init__(self, config):
#         super(SampleBaseDataset, self).__init__()
#
#         # Open list of codes
#         self.config = config
#         self.tokens_table = polars.DataFrame(pq.read_table(config.paths.top_k_events_path))
#         self.tokens = self.tokens_table.unique(subset=["cohort_event"])["cohort_event"].to_list() + ["<unk>"]
#         self.input_info = defaultdict(lambda: {"type": str, "dim": 2})
#
#     def __getitem__(self, index):
#         return None
#
#     def __len__(self):
#         return 0
#
#     def get_all_tokens(
#         self, key: str, remove_duplicates: bool = True, sort: bool = True
#     ) -> List[str]:
#         if key == "list_codes":
#             return self.tokens
#         elif key == "label_codes":
#             return self.tokens  # Nees to be self-supervised
#
#
# class PyHealthLightningModel(WrapperModel):
#     def __init__(self, config: Any):
#         super().__init__()
#         self.config = config
#
#         self.feature_keys =  ["list_codes"]
#         self.label_key = "label_codes"
#
#         with open(config.paths.omop_ontology, "rb") as f:
#             self.ontology = pickle.load(f)
#
#         self.model = eval(config.model.model_class)(
#             dataset=PyHealthWrapperDataset(config),
#             feature_keys=self.feature_keys,
#             label_key=self.label_key,
#             mode= "multilabel",
#         )
#
#         self.hidden_dim = 0
#         if "hidden_dim" in self.model.__dict__:
#             self.hidden_dim = self.model.hidden_dim
#         elif "embedding_dim" in self.model.__dict__:
#             self.hidden_dim = self.model.embedding_dim
#         else:
#             raise ValueError("Model does not have a hidden dimension")
#
#     def collate(self, batch, *args, **kwargs):
#         labels = batch[0]["label"]
#
#         for filter in self.meds_filters:
#             batch = filter.filter(batch)
#             if batch is None:
#                 return batch, labels
#
#         # Serialize the FEMR example into a PyHealth example
#         col_batch = {
#             "patient_id": "patient-0",
#             "visit_id": "visit-0", # Not used
#             "list_codes": [[]],
#         }
#         # Fill in the list_codes
#         for event in batch[0]["patient"]["events"]:
#             for measurement in event["measurements"]:
#                 col_batch["list_codes"][0].append(measurement["code"])
#
#         if len(col_batch["list_codes"][0]) <= 1:
#             return None, None
#
#         col_batch["label_codes"] = [col_batch["list_codes"][0][1:]] # Autoregressive
#
#         labels["boolean_value"] = torch.tensor(labels["boolean_value"]).long().to(self.device)
#         # Drop all events before the diagnosis + configured time
#         return col_batch, labels
#
#     def forward(self, inputs):
#         outputs = self.model(embed=True, **inputs)
#         outputs = outputs["embed"][-1, :]
#         return outputs

