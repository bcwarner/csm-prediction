# SPDX-FileCopyrightText: 2026 Washington University in St. Louis
#
# SPDX-License-Identifier: MIT

"""Test that a newly exported MEDS 0.4.0 dataset preserves the same sharding
order and split assignments as an older MEDS 0.1 dataset.

The old format uses ``patient_id``; the new format uses ``subject_id``.
Both share the same directory layout::

    {root}/data/{train,validation,test}/data_*.parquet
    {root}/metadata/subject_splits.parquet   (new only)

Paths are resolved from the Hydra config (``config.paths.meds_path`` for the
new dataset).  Override ``old_meds_path`` on the command line for the old
dataset::

    python -m etl.test_subject_splits old_meds_path=/path/to/old
"""

import os
import sys
from typing import List

import hydra
import polars
import rootutils
from omegaconf import DictConfig

rootutils.setup_root(__file__, pythonpath=True, cwd=True)

SPLITS = ["train", "validation", "test"]


def _id_column(df: polars.DataFrame) -> str:
    """Return whichever of ``subject_id`` / ``patient_id`` exists."""
    if "subject_id" in df.columns:
        return "subject_id"
    if "label" in df.columns:
        return "label"
    raise KeyError(f"No subject_id or patient_id column in {df.columns}")


def _shard_files(data_dir: str, split: str) -> list[str]:
    split_dir = os.path.join(data_dir, split)
    if not os.path.isdir(split_dir):
        return []
    return sorted(
        f for f in os.listdir(split_dir) if f.endswith(".parquet")
    )


def _load_ids(path: str) -> List[int]:
    df = polars.read_parquet(path)
    col = _id_column(df)
    if col == "label":
        df = df.unnest(col)
        col = "patient_id"
    return df[col].unique().to_list()


def test_shard_order(old_root: str, new_root: str) -> bool:
    """Check that every shard file contains the same patient set."""
    old_data = os.path.join(old_root)
    new_data = os.path.join(new_root, "data")
    ok = True

    for split in SPLITS:
        old_files = _shard_files(old_data, split)
        new_files = _shard_files(new_data, split)

        # Should be a subset
        # if old_files != new_files:
        #     print(f"[FAIL] {split}: shard file lists differ")
        #     print(f"  old: {old_files}")
        #     print(f"  new: {new_files}")
        #     ok = False
        #     continue

        for fname in new_files:
            old_fname = os.path.join(old_data, split, fname.replace("data", "patients"))
            old_ids = _load_ids(old_fname)
            new_ids = _load_ids(os.path.join(new_data, split, fname))

            if old_ids != new_ids:
                only_old = set(old_ids) - set(new_ids)
                only_new = set(new_ids) - set(old_ids)
                print(f"[FAIL] {split}/{fname}: patient sets differ "
                      f"(only_old={len(only_old)}, only_new={len(only_new)})")
                ok = False
            else:
                print(f"[OK]   {split}/{fname}: {len(old_ids)} patients match")

    return ok


def test_split_assignment(old_root: str, new_root: str) -> bool:
    """Check that the same patients end up in the same split."""
    old_data = os.path.join(old_root, "data")
    new_data = os.path.join(new_root, "data")
    ok = True

    for split in SPLITS:
        old_ids: set[int] = set()
        new_ids: set[int] = set()

        for fname in _shard_files(old_data, split):
            old_ids |= set(_load_ids(os.path.join(old_data, split, fname)))
        for fname in _shard_files(new_data, split):
            new_ids |= set(_load_ids(os.path.join(new_data, split, fname)))

        if old_ids != new_ids:
            only_old = old_ids - new_ids
            only_new = new_ids - old_ids
            print(f"[FAIL] split={split}: patient sets differ "
                  f"(only_old={len(only_old)}, only_new={len(only_new)})")
            ok = False
        else:
            print(f"[OK]   split={split}: {len(old_ids)} patients match")

    return ok


def test_subject_splits_parquet(new_root: str) -> bool:
    """Verify subject_splits.parquet is consistent with the shard directories."""
    splits_path = os.path.join(new_root, "metadata", "subject_splits.parquet")
    if not os.path.exists(splits_path):
        print("[FAIL] metadata/subject_splits.parquet not found")
        return False

    splits_df = polars.read_parquet(splits_path)
    col = _id_column(splits_df)
    split_map = {row[col]: row["split"] for row in splits_df.iter_rows(named=True)}

    # MEDS split names -> directory names
    meds_to_dir = {"train": "train", "tuning": "validation", "held_out": "test"}
    new_data = os.path.join(new_root, "data")
    ok = True

    for meds_split, dir_name in meds_to_dir.items():
        dir_ids: set[int] = set()
        for fname in _shard_files(new_data, dir_name):
            dir_ids |= set(_load_ids(os.path.join(new_data, dir_name, fname)))

        parquet_ids = {sid for sid, s in split_map.items() if s == meds_split}

        if dir_ids != parquet_ids:
            only_dir = dir_ids - parquet_ids
            only_parquet = parquet_ids - dir_ids
            print(f"[FAIL] subject_splits vs data/{dir_name}: "
                  f"only_in_dir={len(only_dir)}, only_in_parquet={len(only_parquet)}")
            ok = False
        else:
            print(f"[OK]   subject_splits {meds_split} <-> data/{dir_name}: "
                  f"{len(dir_ids)} patients match")

    return ok


@hydra.main(config_path=os.path.join(os.getcwd(), "conf"),
            config_name="config",
            version_base="1.1")
def main(config: DictConfig) -> None:
    new_root = config.paths.meds_path
    old_root = config.old_meds_path

    results = []

    print(f"Old dataset: {old_root}")
    print(f"New dataset: {new_root}")

    print("\n=== Shard order ===")
    results.append(test_shard_order(old_root, new_root))

    print("\n=== Split assignment ===")
    results.append(test_split_assignment(old_root, new_root))

    print("\n=== subject_splits.parquet consistency ===")
    results.append(test_subject_splits_parquet(new_root))

    if all(results):
        print("\nAll checks passed.")
    else:
        print("\nSome checks FAILED.")
        sys.exit(1)


if __name__ == "__main__":
    main()