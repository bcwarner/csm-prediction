# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

# Imports all CSV files from the directory into our DB.
import os
import random
import shutil
import sys

import hydra
import numpy as np
import psycopg as postgres
import urllib3

import meds
from datetime import datetime
from datetime import date
from collections import defaultdict
import pyarrow as pa
import pyarrow.parquet as pq
import polars

from joblib import Parallel, delayed
from omegaconf import DictConfig

import rootutils
from tqdm import tqdm
import pickle


rootutils.setup_root(__file__, pythonpath=True, cwd=True)

@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig) -> None:
    export_path_fmt = config.sql.export_path_fmt
    export_path = export_path_fmt.format(sql_name=config.sql.name)
    # Make new output directory if it doesn't exist.
    if not os.path.exists(export_path):
        os.makedirs(export_path)


    cohort_contorl_mathcing_list_path_fmt = config.sql.cohort_control_matching_list_path_fmt
    single_diagnosis_patients_path_fmt = config.sql.single_diagnosis_patients_path_fmt

    def invert_dict(d): # Less spaghetti
        return {v: k for k, v in d.items()}

    # Join the two matching lists:
    cohort_control_matching_dfs = []
    for source in config.sql.sources:
        cohort_control_matching_list_path = cohort_contorl_mathcing_list_path_fmt.format(sql_name=source.name)
        cohort_control_matching_df = polars.read_parquet(cohort_control_matching_list_path)
        # Rename the columns
        cohort_control_matching_df = cohort_control_matching_df.rename(invert_dict(source.cohort_control_matching_list))
        cohort_control_matching_dfs.append(cohort_control_matching_df)
    cohort_control_matching_dfs = polars.concat(cohort_control_matching_dfs)
    cohort_control_matching_dfs.write_parquet(cohort_contorl_mathcing_list_path_fmt.format(sql_name=config.sql.name))

    # Join the two single diagnosis patients lists:
    single_diagnosis_patients_dfs = []
    for source in config.sql.sources:
        single_diagnosis_patients_path = single_diagnosis_patients_path_fmt.format(sql_name=source.name)
        single_diagnosis_patients_df = polars.read_parquet(single_diagnosis_patients_path)
        # Rename the columns
        single_diagnosis_patients_df = single_diagnosis_patients_df.rename(invert_dict(source.single_diagnosis_patients))
        single_diagnosis_patients_dfs.append(single_diagnosis_patients_df)
    single_diagnosis_patients_dfs = polars.concat(single_diagnosis_patients_dfs)
    single_diagnosis_patients_dfs.write_parquet(single_diagnosis_patients_path_fmt.format(sql_name=config.sql.name))


    shards = defaultdict(list)
    for source in config.sql.sources:
        # Combine the data shards
        export_path_str = export_path_fmt.format(sql_name=source.name)
        for split in os.listdir(export_path_str):
            split_path = os.path.join(export_path_str, split)
            shards[(source.name, split)].extend([os.path.join(split_path, shard) for shard in os.listdir(split_path)])

    # Shuffle the shards
    for split in shards:
        random.shuffle(shards[split])

    # Save the shards to new split directory
    for source_name, split_name in shards:
        export_path_str = export_path_fmt.format(sql_name=config.sql.name)
        split_path = os.path.join(export_path_str, split_name)
        if not os.path.exists(split_path):
            os.makedirs(split_path)

        for shard in tqdm(shards[(source_name, split_name)], desc=f"Copying {split_name} shards"):
            new_shard_path = os.path.join(split_path, source_name + "_" + shard.split("/")[-1])
            os.system(f"cp {shard} {new_shard_path}")


if __name__ == "__main__":
    main()
