# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

import datetime
from typing import Set

import datasets
import lightning as pl
import datasets as ds
import os
import sys
import hydra
import numpy as np
import pandas as pd
from datasets import load_dataset, Split
from collections import defaultdict
from femr.models.processor import FEMRBatchProcessor, BatchCreator
from joblib import Parallel, delayed
from omegaconf import DictConfig, OmegaConf
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds
import polars
import meds
import pickle

from torch.utils.data import DataLoader, Subset, Dataset, ConcatDataset, IterableDataset
import torch
from tqdm import tqdm

# MEDS 0.4.0 schemas (flat row structure)
data_schema = meds.DataSchema.schema()
label_schema = meds.LabelSchema.schema()

# Birth/death code constants (changed in MEDS 0.4.0)
BIRTH_CODE = meds.birth_code  # "MEDS_BIRTH"
DEATH_CODE = meds.death_code  # "MEDS_DEATH"

def collate_fn(batch):
    return batch


# ---------------------------------------------------------------------------
# MEDS 0.1.0 compatibility shim
# ---------------------------------------------------------------------------

def _flatten_meds_01_shard(df: polars.DataFrame) -> tuple[polars.DataFrame, polars.DataFrame]:
    """Flatten a MEDS 0.1.0 per-patient DataFrame into (data_df, label_df).

    Input schema (one row per patient):
        patient: Struct{patient_id, static_measurements: List[Struct{...}],
                        events: List[Struct{time, measurements: List[Struct{...}]}]}
        label:   Struct{patient_id, prediction_time, boolean_value}

    Output data_df matches the MEDS 0.4.0 flat row schema used by the rest of
    this pipeline (subject_id, time, code, numeric_value, text_value,
    datetime_value, metadata).  Static measurements are emitted with time=null.
    """
    label_df = df.select([
        polars.col("label").struct.field("patient_id").alias("subject_id"),
        polars.col("label").struct.field("prediction_time"),
        polars.col("label").struct.field("boolean_value"),
    ])

    patient_df = (
        df.select(polars.col("patient").struct.unnest())
        .rename({"patient_id": "subject_id"})
    )

    # Timed measurements: explode events list, then measurements list
    events_df = (
        patient_df.select(["subject_id", "events"])
        .explode("events")
        .with_columns([
            polars.col("events").struct.field("time"),
            polars.col("events").struct.field("measurements"),
        ])
        .drop("events")
        .explode("measurements")
        .with_columns(polars.col("measurements").struct.unnest())
        .drop("measurements")
    )

    # Static measurements: no time → null
    static_df = (
        patient_df.select(["subject_id", "static_measurements"])
        .explode("static_measurements")
        .with_columns(polars.col("static_measurements").struct.unnest())
        .drop("static_measurements")
        .with_columns(polars.lit(None).cast(polars.Datetime("us")).alias("time"))
    )

    data_df = polars.concat([events_df, static_df], how="diagonal_relaxed")
    return data_df, label_df


def _meds_gen_from_v1_shard(shard_path: str, skip_positive: bool = False):
    """Yield {patient, label} dicts from one MEDS 0.1.0 patients_N.parquet shard."""
    df = polars.read_parquet(shard_path)
    data_df, label_df = _flatten_meds_01_shard(df)

    if skip_positive:
        label_df = label_df.filter(polars.col("boolean_value") != True)

    data_by_subject = data_df.partition_by("subject_id", as_dict=True)
    for label_row in label_df.iter_rows(named=True):
        subject_id = label_row["subject_id"]
        if (subject_id,) not in data_by_subject:
            continue
        yield {"patient": data_by_subject[(subject_id,)], "label": label_row}


class _MEDSv1IterableDataset(IterableDataset):
    """Streams MEDS 0.1.0 patients_N.parquet shards, emitting flat 0.4.0 rows."""
    def __init__(self, shard_paths: list, skip_positive: bool = False):
        self.shard_paths = shard_paths
        self.skip_positive = skip_positive

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        paths = (
            self.shard_paths
            if worker_info is None
            else self.shard_paths[worker_info.id::worker_info.num_workers]
        )
        for path in paths:
            yield from _meds_gen_from_v1_shard(path, self.skip_positive)


def _meds_split_dataset_v1(split_dir: str, skip_positive: bool = False) -> IterableDataset:
    """Build a streaming dataset for one MEDS 0.1.0 split directory."""
    if not os.path.isdir(split_dir):
        return _MEDSv1IterableDataset([])
    shard_paths = sorted(
        os.path.join(split_dir, f)
        for f in os.listdir(split_dir)
        if f.startswith("patients_") and f.endswith(".parquet")
    )
    return _MEDSv1IterableDataset(shard_paths, skip_positive=skip_positive)


# ---------------------------------------------------------------------------

def _meds_gen_from_shard(data_path: str, label_path: str, skip_positive: bool = False):
    """Yield {patient, label} dicts from one matched (data_N, labels_N) shard pair.

    Each yielded item has:
      "patient": polars DataFrame of flat MEDS 0.4.0 rows for that subject
      "label":   dict with subject_id, prediction_time, boolean_value, ...

    If skip_positive=True, subjects with boolean_value=True are excluded.
    """
    data_df = polars.read_parquet(data_path)
    label_df = polars.read_parquet(label_path)
    if skip_positive:
        label_df = label_df.filter(polars.col("boolean_value") != True)
    data_by_subject = data_df.partition_by("subject_id", as_dict=True)
    for label_row in label_df.iter_rows(named=True):
        subject_id = label_row["subject_id"]
        if (subject_id,) not in data_by_subject:
            continue
        yield {
            "patient": data_by_subject[(subject_id,)],
            "label": label_row,
        }


class _MEDSIterableDataset(IterableDataset):
    """Chains shard generators without HuggingFace, avoiding pyarrow serialization of polars DataFrames."""
    def __init__(self, shard_pairs, skip_positive: bool = False):
        self.shard_pairs = shard_pairs
        self.skip_positive = skip_positive

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            shard_pairs = self.shard_pairs
        else:
            shard_pairs = self.shard_pairs[worker_info.id::worker_info.num_workers]
        for data_path, label_path in shard_pairs:
            yield from _meds_gen_from_shard(data_path, label_path, self.skip_positive)


def _meds_gen_from_data_only(data_path: str):
    """Yield {patient, label} dicts from a single data shard with no task labels.

    Each subject gets a synthetic label with all fields set to None so the rest
    of the pipeline (extractors, models) can handle missing label information
    gracefully via label.get(...).
    """
    data_df = polars.read_parquet(data_path)
    for (subject_id,), subject_data in data_df.partition_by("subject_id", as_dict=True).items():
        yield {
            "patient": subject_data,
            "label": {
                "subject_id": subject_id,
                "prediction_time": None,
                "boolean_value": None,
            },
        }


class _MEDSDataOnlyIterableDataset(IterableDataset):
    """Iterates over data shards with no task labels."""
    def __init__(self, data_paths):
        self.data_paths = data_paths

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            data_paths = self.data_paths
        else:
            data_paths = self.data_paths[worker_info.id::worker_info.num_workers]
        for data_path in data_paths:
            yield from _meds_gen_from_data_only(data_path)


def _meds_split_dataset_no_labels(data_dir: str) -> IterableDataset:
    """Build a streaming IterableDataset for one MEDS split without task labels."""
    if not os.path.isdir(data_dir):
        return _MEDSDataOnlyIterableDataset([])
    data_paths = sorted(
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.startswith("data_") and f.endswith(".parquet")
    )
    return _MEDSDataOnlyIterableDataset(data_paths)


def _meds_split_dataset(data_dir: str, labels_dir: str, skip_positive: bool = False) -> IterableDataset:
    """Build a streaming IterableDataset for one MEDS 0.4.0 split."""
    def _indices(directory, prefix, suffix):
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"Expected directory not found: {directory}")
        return {
            int(f[len(prefix):-len(suffix)])
            for f in os.listdir(directory)
            if f.startswith(prefix) and f.endswith(suffix)
        }

    data_indices = _indices(data_dir, "data_", ".parquet")
    label_indices = _indices(labels_dir, "labels_", ".parquet")
    matched = sorted(data_indices & label_indices)
    if not matched:
        raise RuntimeError(
            f"No matching shards between {data_dir} ({len(data_indices)} data shards) "
            f"and {labels_dir} ({len(label_indices)} label shards)"
        )
    shard_pairs = [
        (os.path.join(data_dir, f"data_{idx}.parquet"), os.path.join(labels_dir, f"labels_{idx}.parquet"))
        for idx in matched
    ]
    return _MEDSIterableDataset(shard_pairs, skip_positive=skip_positive)


class MEDSDataModule(pl.LightningDataModule):
    def __init__(self, config: DictConfig):
        super().__init__()
        self.config = config

    def prepare_data(self) -> None:
        meds_path = self.config.paths.meds_path
        task = self.config.model.get("task", None)

        import sys
        self.num_workers = 0 if (self.config.debug or sys.gettrace() is not None) else self.config.train.dataloader_workers

        skip_positive = self.config.model.get("pretrain_skip_positive", False)
        meds_version = self.config.model.get("meds_version", "0.4.0")

        if meds_version == "0.1.0":
            # MEDS 0.1.0: one patients_N.parquet per shard, labels embedded,
            # directory layout is {meds_path}/{split}/ (no "data/" subdirectory).
            meds_path = meds_path.replace("meds", "meds_legacy")
            self.train_dataset = _meds_split_dataset_v1(os.path.join(meds_path, "train"),      skip_positive=skip_positive)
            self.val_dataset   = _meds_split_dataset_v1(os.path.join(meds_path, "validation"), skip_positive=skip_positive)
            self.test_dataset  = _meds_split_dataset_v1(os.path.join(meds_path, "test"),       skip_positive=skip_positive)
            return

        data_root = os.path.join(meds_path, "data")

        if not task:
            # No task labels — iterate over all subjects in the data shards.
            self.train_dataset = _meds_split_dataset_no_labels(os.path.join(data_root, "train"))
            self.val_dataset   = _meds_split_dataset_no_labels(os.path.join(data_root, "validation"))
            self.test_dataset  = _meds_split_dataset_no_labels(os.path.join(data_root, "test"))
        else:
            labels_root = os.path.join(meds_path, "tasks", task)
            if self.config.model.get("train_schedule", None) == "few-shot":
                # Swap validation and test splits for few-shot evaluation
                self.train_dataset = _meds_split_dataset(os.path.join(data_root, "train"),      os.path.join(labels_root, "train"),      skip_positive=skip_positive)
                self.val_dataset   = _meds_split_dataset(os.path.join(data_root, "test"),       os.path.join(labels_root, "test"),       skip_positive=skip_positive)
                self.test_dataset  = _meds_split_dataset(os.path.join(data_root, "validation"), os.path.join(labels_root, "validation"), skip_positive=skip_positive)
            else:
                self.train_dataset = _meds_split_dataset(os.path.join(data_root, "train"),      os.path.join(labels_root, "train"),      skip_positive=skip_positive)
                self.val_dataset   = _meds_split_dataset(os.path.join(data_root, "validation"), os.path.join(labels_root, "validation"), skip_positive=skip_positive)
                self.test_dataset  = _meds_split_dataset(os.path.join(data_root, "test"),       os.path.join(labels_root, "test"),       skip_positive=skip_positive)

            print(
                f"MEDSDataModule shards — train: {len(self.train_dataset.shard_pairs)}, "
                f"val: {len(self.val_dataset.shard_pairs)}, test: {len(self.test_dataset.shard_pairs)}"
            )

    def train_dataloader(self):
        return DataLoader(self.train_dataset,
                          batch_size=self.config.model.batch_size,
                          collate_fn=collate_fn,
                          num_workers=self.num_workers,
                          multiprocessing_context="spawn" if self.num_workers > 0 else None)

    def val_dataloader(self):
        return DataLoader(self.val_dataset,
                          batch_size=self.config.model.batch_size,
                          num_workers=self.num_workers,
                          collate_fn=collate_fn,
                          multiprocessing_context="spawn" if self.num_workers > 0 else None)

    def test_dataloader(self):
        return DataLoader(self.test_dataset,
                          batch_size=self.config.model.batch_size,
                          num_workers=self.num_workers,
                          collate_fn=collate_fn,
                          multiprocessing_context="spawn" if self.num_workers > 0 else None)


class EHRSHOTDataset(Dataset):
    """EHRSHOT dataset using MEDS 0.4.0 flat row format.

    Data is stored as flat polars DataFrames with columns:
    subject_id, time, code, numeric_value, text_value

    Labels are dicts with subject_id instead of patient_id.
    """
    def __init__(self, config: DictConfig):
        super().__init__()
        self.config = config
        self.data_base_path = config.paths.ehrshot_path
        self.data_path = os.path.join(os.path.dirname(self.data_base_path), "ehrshot_meds")
        self.parquet_path = os.path.join(self.data_path, "combined_data.parquet")
        data = polars.read_parquet(os.path.join(self.data_path, "data", "data.parquet"))
        self.labels = {}
        for label_name in os.listdir(os.path.join(self.data_path, "labels")):
            if label_name.startswith("."):
                continue  # Skip hidden files
            labels = polars.read_parquet(
                os.path.join(self.data_path, "labels", label_name, "labels.parquet"))
            self.labels[label_name] = {k: v for (k,), v in labels.partition_by("subject_id", as_dict=True).items()}

        self.subject_splits = polars.read_parquet(os.path.join(self.data_path, "metadata", "subject_splits.parquet"))
        self.codes = polars.read_parquet(os.path.join(self.data_path, "metadata", "codes.parquet"))

        os.makedirs(self.data_path, exist_ok=True)

        # MEDS 0.4.0: Keep data as flat DataFrames partitioned by subject_id
        data_by_subject = data.partition_by("subject_id", as_dict=True)
        self.subjects = {}  # subject_id -> flat polars DataFrame
        self.all_labels = []  # label_idx -> label dict
        self.split_labels = defaultdict(list)  # split -> list of label indices

        split_remap = {"train": "train", "held_out": "test", "tuning": "validation"}
        subject_split_map = {subject: split_remap[split] for subject, split in
                             self.subject_splits["subject_id", "split"].iter_rows()}

        # Process labels using flat dict format (MEDS 0.4.0)
        for tn, task in self.labels.items():
            split_examples = defaultdict(lambda: defaultdict(list))
            for label_df in task.keys():
                label_df = task[label_df]
                labels = label_df.to_dicts()
                for idx, label in enumerate(labels):
                    if tn == "chexpert" or "lab" in tn:
                        bool_value = int(label["integer_value"] > 0)
                    else:
                        bool_value = int(label["boolean_value"])

                    # MEDS 0.4.0: Use flat dict with subject_id instead of meds.Label()
                    label_dict = {
                        "subject_id": label["subject_id"],
                        "prediction_time": label.get("prediction_time"),
                        "boolean_value": label.get("boolean_value"),
                        "integer_value": label.get("integer_value"),
                        "float_value": label.get("float_value"),
                        "categorical_value": label.get("categorical_value"),
                        "task": tn,  # Keep task for downstream use
                    }
                    label_idx = len(self.all_labels)
                    self.all_labels.append(label_dict)
                    split_examples[subject_split_map[label["subject_id"]]][bool_value].append(label_idx)

            # Zipper the examples together
            for split in split_examples.keys():
                output_list = [val for pair in zip(np.random.permutation(split_examples[split][False]), np.random.permutation(split_examples[split][True])) for val in pair]
                if split == "train":
                    output_list = output_list[:(self.config.model.shots.stop * 2)]
                else:
                    output_list = output_list[:10000]
                self.split_labels[split] += output_list

        # MEDS 0.4.0: Store flat data, normalizing the first row's code to BIRTH_CODE
        # EHRSHOT uses SNOMED/3950001 for birth; swap the first row's code if needed.
        for (subject_id,), subject_data in tqdm(data_by_subject.items()):
            first_code = subject_data["code"][0]
            if first_code != BIRTH_CODE:
                subject_data = subject_data.with_columns(
                    polars.when(polars.int_range(polars.len()) == 0)
                    .then(polars.lit(BIRTH_CODE))
                    .otherwise(polars.col("code"))
                    .alias("code")
                )
            self.subjects[subject_id] = subject_data

        del data_by_subject

    def __len__(self):
        return len(self.all_labels)

    def __getitem__(self, label_id):
        """Return flat data structure for MEDS 0.4.0.

        Returns dict with:
        - "patient": flat polars DataFrame with subject's data rows
        - "label": flat label dict with subject_id
        - "task": task name
        """
        label = self.all_labels[label_id]
        subject_id = label["subject_id"]
        return {
            "patient": self.subjects[subject_id],
            "label": label,
            "task": label["task"]
        }

class EHRSHOTDataModule(pl.LightningDataModule):
    def __init__(self, config: DictConfig):
        super().__init__()
        self.dataset = None
        self.config = config

    def prepare_data(self) -> None:
        # self.dataset = EHRSHOTDataset(self.config)

        # self.data_base_path = self.config.paths.ehrshot_path
        # self.data_path = os.path.join(os.path.dirname(self.data_base_path), "ehrshot_meds")
        # self.parquet_path = os.path.join(self.data_path, "combined_data")
        # self.data = polars.read_parquet(os.path.join(self.data_path, "data", "data.parquet"))
        # self.subject_splits = polars.read_parquet(os.path.join(self.data_path, "metadata", "subject_splits.parquet"))
        # if not os.path.exists(self.parquet_path):
        #     split_remap = {"train": "train", "held_out": "test", "tuning": "validation"}
        #     patient_split_map = {patient: split_remap[split] for patient, split in self.subject_splits["subject_id", "split"].iter_rows()}
        #
        #     all_labels = {}
        #     for label_name in os.listdir(os.path.join(self.data_path, "labels")):
        #         if label_name.startswith("."):
        #             continue  # Skip hidden files
        #         labels = polars.read_parquet(
        #             os.path.join(self.data_path, "labels", label_name, "labels.parquet"))
        #         all_labels[label_name] = {k: v for (k,), v in labels.partition_by("subject_id", as_dict=True).items()}
        #
        #     self.codes = polars.read_parquet(os.path.join(self.data_path, "metadata", "codes.parquet"))
        #
        #     os.makedirs(self.data_path, exist_ok=True)
        #     # Older version of MEDS, reorganize.
        #     data_by_patient = self.data.partition_by("subject_id", as_dict=True)
        #     patients_all = defaultdict(list) # By split
        #     patients_by_task = defaultdict(list)
        #     cur_patient = 0
        #     for (patient_id,), data in tqdm(data_by_patient.items(), total=len(data_by_patient), desc="Reformatting patients"):
        #         cur_patient += 1
        #         if cur_patient > 100:
        #             break
        #
        #         # Static measurements are those where omop_table = person
        #         static_rows = data.filter(polars.col("omop_table") == "person")
        #         static_measurements = [meds.Measurement(code=row["code"], datetime_value=row["time"]) for row in
        #                                static_rows.iter_rows(named=True)]
        #
        #         # Breakup days (events) into individual measurements
        #         events = []
        #         cur_event = []
        #         cur_day = data["time"].min().date()
        #         cur_datetime = datetime.datetime.combine(data["time"].min(), datetime.time.min)
        #         birth_code_seen = False
        #
        #         for row in data.iter_rows(named=True):
        #             if row["time"].date() != cur_day:
        #                 events.append(meds.Event(time=cur_datetime, measurements=cur_event))
        #                 cur_event = []
        #                 cur_day = row["time"].date()
        #                 cur_datetime = row["time"]
        #             cur_event.append(
        #                 meds.Measurement(code=row["code"], datetime_value=row["time"], numeric_value=row["numeric_value"]))
        #             if row["code"] == meds.birth_code:
        #                 birth_code_seen = True
        #
        #         # Add birth event if not present
        #         if not birth_code_seen:
        #             # Prepend birth event
        #             events.insert(0, meds.Event(time=static_measurements[0]["datetime_value"], measurements=[
        #                 meds.Measurement(code=meds.birth_code, datetime_value=static_measurements[0]["datetime_value"])]))
        #
        #         # Append remaining event
        #         events.append(meds.Event(time=cur_datetime, measurements=cur_event))
        #         patient = meds.Patient(patient_id=patient_id, events=events, static_measurements=static_measurements)
        #         # for task in all_labels.keys():
        #         #     if patient_id not in all_labels[task]:
        #         #         continue
        #         #     label_data = all_labels[task][patient_id]
        #         #     # Take last row
        #         #     labels = label_data.to_dicts()
        #         #     for label in labels:
        #         #         label = meds.Label(**label, patient_id=label["subject_id"])
        #         #         patients_by_task[task].append({"patient": patient, "label": label, "task": task})
        #
        #     pass
        #
        #     # Flatten into a single dict
        #     for task, patients in tqdm(patients_by_task.items(), desc="Flattening"):
        #         # Get random train/validation/set patients
        #         patients_indices = np.random.permutation(len(patients))
        #         patients_added_count = defaultdict(int)
        #         for idx in patients_indices:
        #             patient_id = patients[idx]["label"]["patient_id"]
        #             split = patient_split_map[patient_id]
        #             if split != "test" and patients_added_count[split] >= self.config.model.shots.stop:
        #                 patients_all[split].append({"patient_id": patient_id, "task": task, "idx": idx, **patients[idx]})
        #                 patients_added_count[split] += 1
        #
        #     # Write to parquet
        #     for split, patients in patients_all.items():
        #         split_path = os.path.join(self.data_path, split)
        #         os.makedirs(split_path, exist_ok=True)
        #         pq.write_table(patients_all, split_path)

        # dataset_keys = []
        # while "train" not in dataset_keys or "validation" not in dataset_keys or "test" not in dataset_keys:
        #     self.dataset = load_dataset(self.parquet_path, streaming=True)
        #     dataset_keys = self.dataset.keys()

        # self.train_dataset = self.dataset["train"]
        # self.test_dataset = self.dataset["test"]
        # self.val_dataset = self.dataset["validation"]

        import sys
        self.num_workers = 0 if (self.config.debug or sys.gettrace() is not None) else self.config.train.dataloader_workers

        dataset = EHRSHOTDataset(self.config)
        self.train_dataset = Subset(dataset, dataset.split_labels["train"])
        self.val_dataset = Subset(dataset, dataset.split_labels["test"])  # val uses held-out for k-shot eval
        self.test_dataset = Subset(dataset, dataset.split_labels["test"])

        # Old: load pre-processed ehrshot_meds_out (required running etl/ehrshot_prepare.py)
        # data_base_path = self.config.paths.ehrshot_path
        # output_path = os.path.join(data_base_path, "ehrshot_meds_out")
        # limited_eval = self.config.model.get("limited_eval", False)
        # if limited_eval:
        #     output_path += "_limited_eval"
        # dataset_keys = []
        # while "train" not in dataset_keys or "validation" not in dataset_keys or "test" not in dataset_keys:
        #     self.dataset = load_dataset(output_path, streaming=True)
        #     dataset_keys = self.dataset.keys()
        # self.train_dataset = self.dataset["train"]
        # self.test_dataset = self.dataset["test"]
        # self.val_dataset = self.dataset["test"]

    def train_dataloader(self):
        return DataLoader(self.train_dataset,
                          batch_size=self.config.model.batch_size,
                          collate_fn=collate_fn,
                          num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_dataset,
                          batch_size=self.config.model.batch_size,
                          num_workers=self.num_workers,
                          collate_fn=collate_fn)

    def test_dataloader(self):
        return DataLoader(self.test_dataset,
                          batch_size=self.config.model.batch_size,
                          num_workers=self.num_workers,
                          collate_fn=collate_fn)

class MIMICDataModule(pl.LightningDataModule):
    def __init__(self, config: DictConfig):
        super().__init__()
        self.config = config

    def prepare_data(self) -> None:
        meds_path = self.config.paths.meds_path
        data_root = os.path.join(meds_path, "data")
        task_name = self.config.model.task
        labels_root = os.path.join(meds_path, "tasks", task_name)
        import sys
        self.num_workers = 0 if (self.config.debug or sys.gettrace() is not None) else self.config.train.dataloader_workers
        self.train_dataset = _meds_split_dataset(os.path.join(data_root, "train"), os.path.join(labels_root, "train"))
        self.val_dataset = _meds_split_dataset(os.path.join(data_root, "validation"), os.path.join(labels_root, "validation"))
        self.test_dataset = _meds_split_dataset(os.path.join(data_root, "test"), os.path.join(labels_root, "test"))

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.config.model.batch_size, collate_fn=collate_fn, num_workers=self.num_workers,
                          multiprocessing_context="spawn" if self.num_workers > 0 else None)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.config.model.batch_size, num_workers=self.num_workers, collate_fn=collate_fn,
                          multiprocessing_context="spawn" if self.num_workers > 0 else None)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.config.model.batch_size, num_workers=self.num_workers, collate_fn=collate_fn,
                          multiprocessing_context="spawn" if self.num_workers > 0 else None)


class AbstractsDataModule(pl.LightningDataModule):
    def __init__(self, config: DictConfig):
        super().__init__()
        self.config = config

    def setup(self, stage=None):
        # Load the xlsx file
        self.abstracts_raw = pd.read_excel(self.config.paths.notes_path)

        # Get all abstracts from the Abstract column
        self.abstracts = self.abstracts_raw["Abstract"].values
        # Filter out NaNs
        self.abstracts = [abstract for abstract in self.abstracts if type(abstract) == str]
        # Randomly shuffle the notes into train, val, and test
        np.random.shuffle(self.abstracts)
        train_size = int(self.config.data.set_size.train * len(self.abstracts)) + int(self.config.data.set_size.test * len(self.abstracts))
        val_size = int(self.config.data.set_size.val * len(self.abstracts))
        test_size = 0

        self.train_notes = self.abstracts # Using all abstracts for now.
        self.val_notes = self.abstracts[train_size:train_size+val_size]
        self.test_notes = self.val_notes # Not doing hyperparameter tuning.
        pass

    def prepare_data(self) -> None:
        pass

    def train_dataloader(self):
        return DataLoader(self.train_notes,
                          batch_size=self.config.model.batch_size,
                          num_workers=1)

    def val_dataloader(self):
        return DataLoader(self.val_notes,
                          batch_size=self.config.model.batch_size,
                          num_workers=1)

    def test_dataloader(self):
        return DataLoader(self.test_notes,
                          batch_size=self.config.model.batch_size,
                          num_workers=1)
