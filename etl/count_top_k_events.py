# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

"""Count per-code event and patient frequencies split by DCM label.

Reads MEDS 0.4.0 shard pairs directly from data/ and tasks/dcm/.  Output is a
parquet file with per-code counts for positive (DCM, boolean_value=True) and
negative (control, boolean_value=False) patients, suitable for choosing a
vocabulary size for structured EHR models.

If tasks/dcm/ is absent (e.g. MIMIC-IV), all patients are counted together and
their totals appear in the negative_* columns (positive_* will be zero).

Output columns:
  code                   -- MEDS code string
  positive_event_count   -- total event rows for that code across positive patients
  negative_event_count   -- total event rows for that code across negative patients
  positive_patient_count -- number of positive patients with at least one row of that code
  negative_patient_count -- number of negative patients with at least one row of that code

Usage:
    python etl/count_top_k_events.py
"""
import os
from collections import defaultdict

import hydra
import polars
import pyarrow.parquet as pq
import rootutils
from omegaconf import DictConfig
from tqdm import tqdm

rootutils.setup_root(__file__, pythonpath=True, cwd=True)


def _parquet_indices(directory: str, prefix: str, suffix: str) -> set:
    if not os.path.isdir(directory):
        return set()
    return {
        int(f[len(prefix):-len(suffix)])
        for f in os.listdir(directory)
        if f.startswith(prefix) and f.endswith(suffix)
    }


def _find_shard_pairs(data_dir: str, labels_dir: str):
    """Return sorted list of (data_path, label_path) for matched shard indices."""
    matched = sorted(
        _parquet_indices(data_dir, "data_", ".parquet")
        & _parquet_indices(labels_dir, "labels_", ".parquet")
    )
    return [
        (
            os.path.join(data_dir, f"data_{idx}.parquet"),
            os.path.join(labels_dir, f"labels_{idx}.parquet"),
        )
        for idx in matched
    ]


def _find_data_shards(data_dir: str):
    """Return sorted list of data shard paths (no labels required)."""
    return [
        os.path.join(data_dir, f"data_{idx}.parquet")
        for idx in sorted(_parquet_indices(data_dir, "data_", ".parquet"))
    ]


def _process_shard_unlabeled(data_path: str):
    """Count code occurrences for one data shard (no label file).

    Returns two defaultdict(int):
      event  -- total event rows per code
      patient -- unique patients with that code
    """
    event: defaultdict = defaultdict(int)
    patient: defaultdict = defaultdict(int)

    data_df = polars.read_parquet(data_path)
    data_by_subject = data_df.partition_by("subject_id", as_dict=True)

    for (subject_id,), subject_df in data_by_subject.items():
        codes_seen = set(subject_df["code"].to_list())
        for row in subject_df["code"].value_counts().iter_rows(named=True):
            event[row["code"]] += row["count"]
        for code in codes_seen:
            patient[code] += 1

    return event, patient


def _process_shard(data_path: str, label_path: str):
    """Count code occurrences for one shard pair.

    Returns four defaultdict(int):
      pos_event, neg_event  -- total event rows per code
      pos_patient, neg_patient -- unique patients with that code
    """
    pos_event = defaultdict(int)
    neg_event = defaultdict(int)
    pos_patient = defaultdict(int)
    neg_patient = defaultdict(int)

    data_df = polars.read_parquet(data_path)
    label_df = polars.read_parquet(label_path)

    label_map = {
        row["subject_id"]: row["boolean_value"]
        for row in label_df.iter_rows(named=True)
    }

    data_by_subject = data_df.partition_by("subject_id", as_dict=True)

    for (subject_id,), subject_df in data_by_subject.items():
        is_positive = label_map.get(subject_id)
        if is_positive is None:
            continue

        codes_seen = set(subject_df["code"].to_list())
        code_counts = subject_df["code"].value_counts()

        if is_positive:
            for row in code_counts.iter_rows(named=True):
                pos_event[row["code"]] += row["count"]
            for code in codes_seen:
                pos_patient[code] += 1
        else:
            for row in code_counts.iter_rows(named=True):
                neg_event[row["code"]] += row["count"]
            for code in codes_seen:
                neg_patient[code] += 1

    return pos_event, neg_event, pos_patient, neg_patient


@hydra.main(
    config_path=os.path.join(os.getcwd(), "conf"),
    config_name="config",
    version_base="1.1",
)
def main(config: DictConfig) -> None:
    meds_path = config.paths.meds_path
    output_path = config.paths.top_k_events_path

    data_root = os.path.join(meds_path, "data")
    labels_root = os.path.join(meds_path, "tasks", "dcm")

    pos_event: defaultdict = defaultdict(int)
    neg_event: defaultdict = defaultdict(int)
    pos_patient: defaultdict = defaultdict(int)
    neg_patient: defaultdict = defaultdict(int)

    # Collect shard pairs that have matching DCM label files.
    all_pairs = []
    for split in ["train", "validation", "test"]:
        all_pairs.extend(
            _find_shard_pairs(
                os.path.join(data_root, split),
                os.path.join(labels_root, split),
            )
        )

    if all_pairs:
        print(f"Processing {len(all_pairs)} shard pairs across all splits (DCM labels)…")
        for data_path, label_path in tqdm(all_pairs, desc="Shards"):
            pe, ne, pp, np_ = _process_shard(data_path, label_path)
            for code, cnt in pe.items():
                pos_event[code] += cnt
            for code, cnt in ne.items():
                neg_event[code] += cnt
            for code, cnt in pp.items():
                pos_patient[code] += cnt
            for code, cnt in np_.items():
                neg_patient[code] += cnt
    else:
        print("No DCM label shards found — counting all patients without label split.")
        all_shards = []
        for split in ["train", "validation", "test"]:
            all_shards.extend(_find_data_shards(os.path.join(data_root, split)))
        print(f"Processing {len(all_shards)} data shards across all splits…")
        for data_path in tqdm(all_shards, desc="Shards"):
            ev, pt = _process_shard_unlabeled(data_path)
            for code, cnt in ev.items():
                neg_event[code] += cnt
            for code, cnt in pt.items():
                neg_patient[code] += cnt

    all_codes = set(pos_event.keys()) | set(neg_event.keys())
    print(f"Found {len(all_codes):,} unique codes total.")

    rows = [
        {
            "code": code,
            "positive_event_count": pos_event[code],
            "negative_event_count": neg_event[code],
            "positive_patient_count": pos_patient[code],
            "negative_patient_count": neg_patient[code],
        }
        for code in sorted(all_codes)
    ]

    df = polars.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pq.write_table(df.to_arrow(), output_path)
    print(f"Saved results to {output_path}")

    # Summary table to help pick a vocabulary cutoff
    for min_patients in [10, 50, 100, 200, 500, 1000]:
        n_codes = df.filter(
            (polars.col("positive_patient_count") >= min_patients)
            | (polars.col("negative_patient_count") >= min_patients)
        ).height
        print(
            f"  Codes seen in >= {min_patients:>5} patients (either group): "
            f"{n_codes:,}  ({100 * n_codes / max(len(all_codes), 1):.1f}%)"
        )


if __name__ == "__main__":
    main()
