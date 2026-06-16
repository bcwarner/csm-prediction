# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

import os
from collections import defaultdict

import femr
import hydra
import meds
import datetime

import numpy as np
import polars
import pyarrow.parquet as pq
from femr.models.processor import FEMRBatchProcessor
from femr.models.tokenizer import FEMRTokenizer
from omegaconf import DictConfig
from tqdm import tqdm

import rootutils

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

from structured.data import MEDSDataModule
from structured.filters import ValidPatientMEDSFilter


@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig):
    data_module = MEDSDataModule(config)
    data_module.prepare_data()

    data_module = MEDSDataModule(config)
    data_module.prepare_data()
    tokenizer = FEMRTokenizer.from_pretrained(config.model.pretrained_model_name)

    valid_patients_filter = ValidPatientMEDSFilter(config)


    cohort_counts = defaultdict(int)
    control_counts = defaultdict(int)
    if not os.path.exists(config.paths.top_k_events_path):
        for batch, in tqdm(data_module.train_dataloader()):
            if batch["patient"]["patient_id"] not in valid_patients_filter.valid_patients:
                continue

            if batch["patient"]["patient_id"] in valid_patients_filter.cohort_patients:
                for event in batch["patient"]["events"]:
                    for measurement in event["measurements"]:
                        cohort_counts[measurement["code"]] += 1

            elif batch["patient"]["patient_id"] in valid_patients_filter.control_patients:
                for event in batch["patient"]["events"]:
                    for measurement in event["measurements"]:
                        control_counts[measurement["code"]] += 1

        # Collate
        rows = []
        for k in set(control_counts.keys()).union(control_counts.keys()):
            row = {
                "cohort_event": k,
                "cohort_count": cohort_counts[k],
                "control_count": control_counts[k],
            }
            rows.append(row)

        df = polars.DataFrame(rows)
        top_k_events_df = df.to_arrow()
        pq.write_table(top_k_events_df, config.paths.top_k_events_path)
    else:
        top_k_events_df = polars.read_parquet(config.paths.top_k_events_path)

    # Get top k events
    k_events = config.model.new_vocab
    # Find the top cohort events by count
    top_k_control_events = top_k_events_df.sort(by="control_count", descending=True)["cohort_event"].to_list()
    # Find the top control events by ratio of cohort to control count
    top_k_cohort_events = top_k_events_df.lazy().with_columns(
        (polars.col("cohort_count") / polars.col("control_count")).alias("lr")).collect()
    top_k_cohort_events = top_k_cohort_events.sort(by="lr", descending=True)["cohort_event"].to_list()

    # Get the existing tokens
    existing_tokens = tokenizer.code_lookup.keys()
    new_tokens = set()
    for i, code in enumerate(top_k_cohort_events):
        if code not in existing_tokens:
            new_tokens.add(code)
        if len(new_tokens) >= k_events:
            break
    # If room, add the control events
    for i, code in enumerate(top_k_control_events):
        if len(new_tokens) >= k_events:
            break
        if code not in existing_tokens:
            new_tokens.add(code)


    new_tokens = [{'code_string': code, 'text_string': '', 'type': 'code', 'val_end': 0.0, 'val_start': 0.0, 'weight': 1e-6} for code in new_tokens]

    tokenizer.dictionary["vocab"].extend(list(new_tokens))
    tokenizer.save_pretrained(config.paths.new_model)

if __name__ == "__main__":
    main()