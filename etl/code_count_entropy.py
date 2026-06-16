# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

import os
from collections import defaultdict

import pandas
import rootutils

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

import femr
import hydra

import numpy as np
import polars
from omegaconf import DictConfig
from tqdm import tqdm

import pickle


def _load_positive_subject_ids(meds_path: str) -> set:
    """Load subject IDs with boolean_value=True from MEDS 0.4.0 label files."""
    positive_ids: set = set()
    labels_dir = os.path.join(meds_path, "labels")
    if not os.path.isdir(labels_dir):
        # Fall back to tasks/dcm/ layout
        labels_dir = os.path.join(meds_path, "tasks", "dcm")
    if not os.path.isdir(labels_dir):
        return positive_ids
    for split in os.listdir(labels_dir):
        split_dir = os.path.join(labels_dir, split)
        if not os.path.isdir(split_dir):
            # Might be a flat file
            if split.endswith(".parquet"):
                df = polars.read_parquet(os.path.join(labels_dir, split))
                if "boolean_value" in df.columns:
                    positive_ids |= set(
                        df.filter(polars.col("boolean_value") == True)["subject_id"].to_list()
                    )
            continue
        for fname in os.listdir(split_dir):
            if not fname.endswith(".parquet"):
                continue
            df = polars.read_parquet(os.path.join(split_dir, fname))
            if "boolean_value" in df.columns:
                positive_ids |= set(
                    df.filter(polars.col("boolean_value") == True)["subject_id"].to_list()
                )
    return positive_ids


def _process_shard(shard_path, positive_ids, ontology, debug=False):
    local_pca = defaultdict(int)  # parent_present_code_absent
    local_pcp = defaultdict(int)  # parent_present_code_present
    local_pp = defaultdict(int)   # parent_present
    local_codes = set()
    local_patients = 0
    local_measurements = defaultdict(list)

    shard_df = polars.read_parquet(shard_path)
    if positive_ids:
        shard_df = shard_df.filter(~polars.col("subject_id").is_in(positive_ids))

    for (subject_id,), subject_df in shard_df.group_by("subject_id"):
        codes_seen = set(subject_df["code"].unique().to_list())
        local_patients += 1

        numeric_df = subject_df.filter(polars.col("numeric_value").is_not_null())
        for code, val in zip(numeric_df["code"].to_list(), numeric_df["numeric_value"].to_list()):
            local_measurements[code].append(val)

        for code in codes_seen:
            local_pp[code] += 1
            for p in ontology.get_all_parents(code):
                if p in codes_seen:
                    local_pcp[p] += 1
            for child in ontology.get_children(code):
                if child not in codes_seen:
                    local_pca[child] += 1

        local_codes.update(codes_seen)
        if debug and local_patients > 100:
            break

    return local_pca, local_pcp, local_pp, local_codes, local_patients, local_measurements


def analyze(config: DictConfig, ontology):
    meds_path = config.paths.meds_path

    # Load positive (label=True) subject IDs to skip
    positive_ids = _load_positive_subject_ids(meds_path)
    print(f"Skipping {len(positive_ids)} patients with boolean_value=True")

    # Read all data shards from the MEDS 0.4.0 directory structure
    data_dir = os.path.join(meds_path, "data")
    shard_paths = []
    for split in os.listdir(data_dir):
        split_dir = os.path.join(data_dir, split)
        if not os.path.isdir(split_dir):
            continue
        for fname in sorted(os.listdir(split_dir)):
            if fname.endswith(".parquet"):
                shard_paths.append(os.path.join(split_dir, fname))

    debug = config.debug

    # Merge per-shard results incrementally to avoid holding all shards in memory at once
    parent_present_code_absent = defaultdict(int)  # C => N(O, ~C)
    parent_present_code_present = defaultdict(int)  # C => N(O, C)
    parent_present = defaultdict(int)  # O => N(O)
    all_codes = set()
    total_patients: int = 0
    code_measurements = defaultdict(list)  # Measurement

    for shard_path in tqdm(shard_paths, desc="Shards"):
        local_pca, local_pcp, local_pp, local_codes, local_patients, local_measurements = _process_shard(shard_path, positive_ids, ontology, debug)
        total_patients += local_patients
        all_codes.update(local_codes)
        for code, count in local_pca.items():
            parent_present_code_absent[code] += count
        for code, count in local_pcp.items():
            parent_present_code_present[code] += count
        for code, count in local_pp.items():
            parent_present[code] += count
        for code, measurements in local_measurements.items():
            code_measurements[code].extend(measurements)

    # Collate
    rows = []
    for code in tqdm(all_codes):
        p_o_not_c = parent_present_code_absent[code] / total_patients
        p_o_c = parent_present_code_present[code] / total_patients
        p_o = parent_present[code] / total_patients

        h_c_given_o = - p_o_not_c * np.log(p_o_not_c / p_o) - p_o_c * np.log(p_o_c / p_o)

        output = {"code": code, "parent_present_code_absent": parent_present_code_absent[code],
                  "parent_present_code_present": parent_present_code_present[code], "parent_present": parent_present[code],
                  "entropy": h_c_given_o}

        if code in code_measurements:
            output["measurement_mean"] = np.mean(code_measurements[code])
            output["measurement_std"] = np.std(code_measurements[code])
            output["measurement_n"] = len(code_measurements[code])
            # Deciles and statistics
            for i in range(10):
                output[f"measurement_decile_{i}"] = np.percentile(code_measurements[code], i * 10)
            pass
        rows.append(output)

    df = pandas.DataFrame(rows)
    df.to_parquet(config.paths.code_count_path)

def nzero(x):
    if x is None or np.isnan(x):
        return 0
    return x


def combine(config: DictConfig, ontology):
    """
    Combine the cohort and control groups into a single dataframe.
    """
    base_path = config.paths.code_count_path.replace(config.sql.name, "{name}")
    paths = config.get("source_paths")
    dfs = [pandas.read_parquet(base_path.replace("{name}", path)) for path in paths]
    code_results = defaultdict(lambda: defaultdict(float))

    total_patients = 0
    # Count unique subject_ids across all train shards in each source
    total_count_path = config.paths.code_count_path.replace(".parquet", "_total.pkl")
    if not os.path.exists(total_count_path):
        for path in paths:
            train_dir = os.path.join(config.paths.meds_path.replace(config.sql.name, path), "data", "train")
            shards = [f for f in os.listdir(train_dir) if f.endswith(".parquet")]
            for shard in shards:
                df = polars.read_parquet(os.path.join(train_dir, shard))
                total_patients += df["subject_id"].n_unique()
        with open(total_count_path, "wb") as f:
            pickle.dump(total_patients, f)
    else:
        with open(total_count_path, "rb") as f:
            total_patients = pickle.load(f)


    for df in dfs:
        for _, row in df.iterrows():
            code = row["code"]
            code_results[code]["parent_present_code_absent"] += row["parent_present_code_absent"]
            code_results[code]["parent_present_code_present"] += row["parent_present_code_present"]
            code_results[code]["parent_present"] += row["parent_present"]
            if "measurement_mean" in row:
                new_n = nzero(row["measurement_n"]) + nzero(code_results[code]["measurement_n"])
                if new_n > 0:
                    new_mean = (nzero(row["measurement_mean"] * row["measurement_n"]) + nzero(code_results[code]["measurement_mean"] * code_results[code]["measurement_n"])) / new_n
                    new_std = np.sqrt(
                        (nzero(row["measurement_std"] ** 2 * (row["measurement_n"] - 1)) + nzero(code_results[code]["measurement_std"] ** 2 * (code_results[code]["measurement_n"] - 1))) / new_n
                    )
                else:
                    new_mean = np.nan
                    new_std = np.nan
                code_results[code]["measurement_mean"] = new_mean
                code_results[code]["measurement_std"] = new_std
                code_results[code]["measurement_n"] = new_n
                for i in range(10):
                    if new_n > 0:
                        new_decile = (nzero(row[f"measurement_decile_{i}"] * row["measurement_n"]) + nzero(code_results[code][f"measurement_decile_{i}"] * code_results[code]["measurement_n"])) / new_n
                    else:
                        new_decile = np.nan
                    code_results[code][f"measurement_decile_{i}"] = new_decile

    for code in code_results.keys():
        p_o_not_c = code_results[code]["parent_present_code_absent"] / total_patients
        p_o_c = code_results[code]["parent_present_code_present"] / total_patients
        p_o = code_results[code]["parent_present"] / total_patients

        h_c_given_o = - p_o_not_c * np.log(p_o_not_c / p_o) - p_o_c * np.log(p_o_c / p_o)
        code_results[code]["entropy"] = h_c_given_o

    output_df = pandas.DataFrame.from_dict(code_results, orient="index")
    output_df.reset_index(inplace=True)
    output_df.rename(columns={"index": "code"}, inplace=True)
    output_df.to_parquet(config.paths.code_count_path)

    # Also do age at diagnosis
    ages = []

    paths = config.get("source_paths")
    age_base_path = os.path.join(config.paths.characteristics, "age_at_diagnosis.pq").replace(config.sql.name, "{name}")
    age_dfs = [pandas.read_parquet(age_base_path.replace("{name}", path)) for path in paths]
    for df in age_dfs:
        ages.extend(df["age"])
    age_mean = np.mean(ages)
    age_std = np.std(ages)

    age_agg_path = config.paths.code_count_age_path
    with open(age_agg_path, "wb") as f:
        pickle.dump({"mean": age_mean, "std": age_std}, f)


@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig):
    """
    Analyze the frequency of events that occur in the cohort and control groups, and keep the top K from each group.
    """
    with open(config.paths.omop_ontology, "rb") as f:
        ontology: femr.ontology.Ontology = pickle.load(f)

    mode = config.get("mode", "analyze")
    if mode == "analyze":
        analyze(config, ontology)
    elif mode == "combine":
        combine(config, ontology)
    else:
        raise ValueError(f"Unknown task: {mode}")

if __name__ == "__main__":
    main()