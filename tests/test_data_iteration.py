"""Tests that _MEDSIterableDataset yields each example exactly once per epoch.

Verifies that the worker-partitioning fix prevents duplicate iteration when
num_workers > 1 is passed to a PyTorch DataLoader.

Run with:
    pytest tests/test_data_iteration.py -v
    pytest tests/test_data_iteration.py -v --sql=merative
"""

import os
import unittest

import polars
from torch.utils.data import DataLoader

from structured.data import _MEDSIterableDataset, collate_fn


def _hydra_cfg(sql_name: str):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    conf_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "conf"))
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=conf_dir, version_base="1.1"):
        cfg = compose(config_name="config", overrides=[f"sql={sql_name}"])
    GlobalHydra.instance().clear()
    return cfg


def _matched_indices(data_dir: str, labels_dir: str) -> list[int]:
    def _idx(d, prefix, suffix):
        if not os.path.isdir(d):
            return set()
        return {
            int(f[len(prefix):-len(suffix)])
            for f in os.listdir(d)
            if f.startswith(prefix) and f.endswith(suffix)
        }
    return sorted(_idx(data_dir, "data_", ".parquet") & _idx(labels_dir, "labels_", ".parquet"))


def _expected_count(data_dir: str, labels_dir: str, indices: list[int]) -> int:
    """Count subjects present in both label and data shards for the given indices.

    Mirrors the skip logic in _meds_gen_from_shard: subjects in labels that
    have no matching row in the data shard are not yielded.
    """
    total = 0
    for idx in indices:
        label_df = polars.read_parquet(os.path.join(labels_dir, f"labels_{idx}.parquet"))
        data_df = polars.read_parquet(os.path.join(data_dir, f"data_{idx}.parquet"))
        data_ids = set(data_df["subject_id"].unique().to_list())
        total += sum(1 for sid in label_df["subject_id"].to_list() if sid in data_ids)
    return total


class TestMEDSIterationCount(unittest.TestCase):
    """Verify that _MEDSIterableDataset yields each example exactly once per epoch
    for both single-worker and multi-worker DataLoader configurations.

    Uses the train split of the dcm task from the --sql dataset.
    Skipped automatically if the ETL output is not present.
    """

    @classmethod
    def setUpClass(cls):
        from conftest import options as _pytest_options
        sql_name = _pytest_options.get("sql", "bjc")
        cfg = _hydra_cfg(sql_name)

        meds_path = cfg.paths.meds_path
        cls.data_dir = os.path.join(meds_path, "data", "train")
        cls.labels_dir = os.path.join(meds_path, "tasks", "dcm", "train")

        if not os.path.isdir(cls.data_dir) or not os.path.isdir(cls.labels_dir):
            raise unittest.SkipTest(
                f"ETL output not found at {meds_path}; run export_all.py first"
            )

        cls.all_indices = _matched_indices(cls.data_dir, cls.labels_dir)
        if not cls.all_indices:
            raise unittest.SkipTest("No matched shard pairs found in train split")

    def _count_iterations(self, indices: list[int], num_workers: int) -> int:
        shard_pairs = [
            (
                os.path.join(self.data_dir, f"data_{i}.parquet"),
                os.path.join(self.labels_dir, f"labels_{i}.parquet"),
            )
            for i in indices
        ]
        dataset = _MEDSIterableDataset(shard_pairs)
        loader = DataLoader(
            dataset,
            batch_size=1,
            collate_fn=collate_fn,
            num_workers=num_workers,
            multiprocessing_context="spawn" if num_workers > 0 else None,
        )
        return sum(len(batch) for batch in loader)

    # ------------------------------------------------------------------
    # Single shard
    # ------------------------------------------------------------------

    def test_single_shard_no_workers(self):
        """Baseline: single shard, num_workers=0."""
        indices = self.all_indices[:1]
        expected = _expected_count(self.data_dir, self.labels_dir, indices)
        self.assertEqual(self._count_iterations(indices, 0), expected)

    def test_single_shard_with_workers(self):
        """Single shard, num_workers=4: only worker 0 gets the shard."""
        indices = self.all_indices[:1]
        expected = _expected_count(self.data_dir, self.labels_dir, indices)
        self.assertEqual(self._count_iterations(indices, 4), expected)

    # ------------------------------------------------------------------
    # N shards
    # ------------------------------------------------------------------

    def test_n_shards_no_workers(self):
        """First N shards, num_workers=0."""
        indices = self.all_indices[:min(5, len(self.all_indices))]
        expected = _expected_count(self.data_dir, self.labels_dir, indices)
        self.assertEqual(self._count_iterations(indices, 0), expected)

    def test_n_shards_with_workers(self):
        """Primary regression test: the original bug caused 8x duplication here."""
        indices = self.all_indices[:min(5, len(self.all_indices))]
        expected = _expected_count(self.data_dir, self.labels_dir, indices)
        self.assertEqual(self._count_iterations(indices, 8), expected)


if __name__ == "__main__":
    unittest.main()
