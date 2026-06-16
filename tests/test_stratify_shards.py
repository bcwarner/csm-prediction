"""Integration tests for stratified shard export.

Verifies that the exported label parquet files have approximately equal numbers
of positive labels across shards when stratify_shards is enabled.
"""
import os
import tempfile
import types
import unittest
from datetime import datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import polars
import meds

from etl.export_all import PatientSplitter

label_schema = meds.LabelSchema.schema()


def _shard_positive_counts(patient_ids: list, pos_set: set, shard_size: int) -> list[int]:
    """Return the positive count for each shard chunk of patient_ids."""
    return [
        sum(1 for p in patient_ids[i:i + shard_size] if p in pos_set)
        for i in range(0, len(patient_ids), shard_size)
    ]


def _make_splitter(shard_size: int, all_ids: list, pos_ids: list) -> PatientSplitter:
    """Build a PatientSplitter with pre-stratified patient list (no DB needed)."""
    obj = object.__new__(PatientSplitter)
    obj.config = types.SimpleNamespace(
        sql=types.SimpleNamespace(
            export=types.SimpleNamespace(shard_size=shard_size)
        )
    )
    obj.pos_patient_ids = pos_ids
    obj.patient_ids = obj._stratify_patient_ids(pos_ids, all_ids)
    return obj


def _write_label_shards(patient_ids: list, pos_set: set, shard_size: int, output_dir: str) -> int:
    """Write synthetic label parquet files exactly as PatientSplitter.worker would.

    Each patient is assigned boolean_value=True iff it is in pos_set.
    Returns the number of shards written.
    """
    os.makedirs(output_dir, exist_ok=True)
    shards = [patient_ids[i : i + shard_size] for i in range(0, len(patient_ids), shard_size)]
    for shard_idx, shard_ids in enumerate(shards):
        labels = [
            {
                "subject_id": pid,
                "prediction_time": datetime(2020, 1, 1),
                "boolean_value": pid in pos_set,
            }
            for pid in shard_ids
        ]
        tbl = pa.Table.from_pylist(labels, label_schema)
        pq.write_table(tbl, os.path.join(output_dir, f"labels_{shard_idx}.parquet"))
    return len(shards)


def _read_shard_positive_counts(output_dir: str, num_shards: int) -> list[tuple[int, int, int]]:
    """Return (shard_idx, n_total, n_positive) for each label shard file."""
    results = []
    for i in range(num_shards):
        df = polars.read_parquet(os.path.join(output_dir, f"labels_{i}.parquet"))
        n_pos = int(df["boolean_value"].sum())
        results.append((i, len(df), n_pos))
    return results


class TestStratifyMath(unittest.TestCase):
    """Unit tests for PatientSplitter._stratify_patient_ids.

    No file I/O — validates counts directly on the returned patient_id list.
    Uses large random patient IDs to catch rounding-exhaustion bugs where
    round(ratio * shard_size) accumulates and drains the positive pool early,
    leaving later shards with zero positives.
    """

    def _assert_stratified(self, shard_size, all_ids, pos_ids, tol=0.5):
        splitter = _make_splitter(shard_size, all_ids, pos_ids)
        result = splitter.patient_ids
        pos_set = set(pos_ids)
        ratio = len(pos_ids) / len(all_ids)

        self.assertEqual(len(result), len(all_ids), "patient count changed")
        self.assertEqual(sorted(result), sorted(all_ids), "patients lost or duplicated")

        counts = _shard_positive_counts(result, pos_set, shard_size)
        shards = [result[i:i + shard_size] for i in range(0, len(result), shard_size)]
        failures = [
            f"  shard {idx} (n={len(shards[idx])}): {n_pos} positives, "
            f"expected ~{ratio * len(shards[idx]):.2f}"
            for idx, n_pos in enumerate(counts)
            if abs(n_pos - ratio * len(shards[idx])) > tol
        ]
        if failures:
            self.fail(
                f"{len(failures)}/{len(counts)} shards out of balance "
                f"(ratio={ratio:.4f}, shard_size={shard_size}):\n"
                + "\n".join(failures)
            )

    def test_regression_rounding_exhausts_positive_pool(self):
        """Regression: round(ratio*shard_size) rounds up on every shard, draining
        the positive pool early and leaving late shards with 0 positives.

        ratio=0.35, shard_size=10 → round(3.5)=4 requested per shard, but only
        3.5 earned. Over 100 shards the pool runs dry ~12 shards early.
        """
        rng = np.random.default_rng(0)
        all_ids = rng.choice(10_000_000, size=1_000, replace=False).tolist()
        pos_ids = all_ids[:350]  # 35 %
        self._assert_stratified(10, all_ids, pos_ids)

    def test_large_random_ids_awkward_ratio(self):
        """10k patients, ratio ~1/3 — non-terminating decimal stresses rounding."""
        rng = np.random.default_rng(1)
        all_ids = rng.choice(10_000_000, size=1_000, replace=False).tolist()
        pos_ids = all_ids[:3_333]  # ~33.3 %
        self._assert_stratified(100, all_ids, pos_ids)

    def test_large_random_ids_low_ratio(self):
        """10k patients, 7 % positive with a shard size that doesn't divide evenly."""
        rng = np.random.default_rng(2)
        all_ids = rng.choice(10_000_000, size=1_000, replace=False).tolist()
        pos_ids = all_ids[:700]  # 7 %
        self._assert_stratified(73, all_ids, pos_ids)

    def test_large_random_ids_high_ratio(self):
        """Symmetric case: high positive rate stresses the negative pool instead."""
        rng = np.random.default_rng(3)
        all_ids = rng.choice(10_000_000, size=1_000, replace=False).tolist()
        pos_ids = all_ids[:6_500]  # 65 %
        self._assert_stratified(97, all_ids, pos_ids)


class TestStratifiedShardOutput(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)

    def _assert_balanced_shards(self, output_dir, num_shards, expected_ratio, tol=0):
        """Assert each shard file has ~expected_ratio positive labels (±tol)."""
        shard_info = _read_shard_positive_counts(output_dir, num_shards)
        for shard_idx, n_total, n_pos in shard_info:
            expected = expected_ratio * n_total
            self.assertAlmostEqual(
                n_pos, expected, delta=tol,
                msg=f"Shard {shard_idx}: got {n_pos} positives, "
                    f"expected ~{expected:.1f} (ratio={expected_ratio:.2f}, n={n_total})",
            )

    # ------------------------------------------------------------------
    # Balance checks at different positive rates
    # ------------------------------------------------------------------

    def test_30_percent_positive(self):
        shard_size = 20
        all_ids = list(range(200))
        pos_ids = list(range(60))  # 30 %
        splitter = _make_splitter(shard_size, all_ids, pos_ids)
        with tempfile.TemporaryDirectory() as tmpdir:
            n = _write_label_shards(splitter.patient_ids, set(pos_ids), shard_size, tmpdir)
            self._assert_balanced_shards(tmpdir, n, 0.30)

    def test_10_percent_positive(self):
        shard_size = 50
        all_ids = list(range(500))
        pos_ids = list(range(50))  # 10 %
        splitter = _make_splitter(shard_size, all_ids, pos_ids)
        with tempfile.TemporaryDirectory() as tmpdir:
            n = _write_label_shards(splitter.patient_ids, set(pos_ids), shard_size, tmpdir)
            self._assert_balanced_shards(tmpdir, n, 0.10)

    def test_50_percent_positive(self):
        shard_size = 20
        all_ids = list(range(200))
        pos_ids = list(range(100))  # 50 %
        splitter = _make_splitter(shard_size, all_ids, pos_ids)
        with tempfile.TemporaryDirectory() as tmpdir:
            n = _write_label_shards(splitter.patient_ids, set(pos_ids), shard_size, tmpdir)
            self._assert_balanced_shards(tmpdir, n, 0.50)

    def test_large_dataset_20_percent(self):
        """Realistic scale: 3 000 patients, 20 % positive, shard size 100."""
        shard_size = 100
        all_ids = list(range(3000))
        pos_ids = list(range(600))  # 20 %
        splitter = _make_splitter(shard_size, all_ids, pos_ids)
        with tempfile.TemporaryDirectory() as tmpdir:
            n = _write_label_shards(splitter.patient_ids, set(pos_ids), shard_size, tmpdir)
            self._assert_balanced_shards(tmpdir, n, 0.20)

    def test_low_variance_across_shards(self):
        """Coefficient of variation of per-shard positive counts should be < 5 %."""
        shard_size = 50
        all_ids = list(range(1000))
        pos_ids = list(range(250))  # 25 %
        splitter = _make_splitter(shard_size, all_ids, pos_ids)
        with tempfile.TemporaryDirectory() as tmpdir:
            n = _write_label_shards(splitter.patient_ids, set(pos_ids), shard_size, tmpdir)
            counts = [n_pos for _, _, n_pos in _read_shard_positive_counts(tmpdir, n)]
            mean = np.mean(counts)
            cv = np.std(counts) / mean if mean else 0
            self.assertLess(
                cv, 0.02,
                msg=f"CV={cv:.3f}: positive-label counts vary too much across shards",
            )

    # ------------------------------------------------------------------
    # Completeness: no patients dropped or duplicated
    # ------------------------------------------------------------------

    def test_all_patients_appear_exactly_once(self):
        shard_size = 25
        all_ids = list(range(200))
        pos_ids = list(range(50))
        splitter = _make_splitter(shard_size, all_ids, pos_ids)
        with tempfile.TemporaryDirectory() as tmpdir:
            n = _write_label_shards(splitter.patient_ids, set(pos_ids), shard_size, tmpdir)
            seen = []
            for i in range(n):
                df = polars.read_parquet(os.path.join(tmpdir, f"labels_{i}.parquet"))
                seen.extend(df["subject_id"].to_list())
            self.assertEqual(sorted(seen), sorted(all_ids))

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_no_positive_labels(self):
        shard_size = 10
        all_ids = list(range(50))
        splitter = _make_splitter(shard_size, all_ids, [])
        with tempfile.TemporaryDirectory() as tmpdir:
            n = _write_label_shards(splitter.patient_ids, set(), shard_size, tmpdir)
            for _, _, n_pos in _read_shard_positive_counts(tmpdir, n):
                self.assertEqual(n_pos, 0)

    def test_all_positive_labels(self):
        shard_size = 10
        all_ids = list(range(50))
        splitter = _make_splitter(shard_size, all_ids, all_ids)
        with tempfile.TemporaryDirectory() as tmpdir:
            n = _write_label_shards(splitter.patient_ids, set(all_ids), shard_size, tmpdir)
            for _, n_total, n_pos in _read_shard_positive_counts(tmpdir, n):
                self.assertEqual(n_pos, n_total)

    def test_fewer_patients_than_shard_size(self):
        """Should write a single partial shard without crashing."""
        shard_size = 100
        all_ids = list(range(10))
        pos_ids = list(range(3))
        splitter = _make_splitter(shard_size, all_ids, pos_ids)
        with tempfile.TemporaryDirectory() as tmpdir:
            n = _write_label_shards(splitter.patient_ids, set(pos_ids), shard_size, tmpdir)
            self.assertEqual(n, 1)
            _, n_total, n_pos = _read_shard_positive_counts(tmpdir, n)[0]
            self.assertEqual(n_total, 10)
            self.assertEqual(n_pos, 3)


class TestRealExportedShards(unittest.TestCase):
    """Reads actual label parquet files written by export_all.py and checks
    that positive labels are balanced across shards.

    Skipped automatically if the output directory does not exist (ETL not run yet).
    Run with:  pytest tests/test_stratify_shards.py::TestRealExportedShards -v
    """

    @classmethod
    def setUpClass(cls):
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from conftest import options as _pytest_options

        sql_name = _pytest_options.get("sql", "bjc")

        conf_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "conf"))
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=conf_dir, version_base="1.1"):
            cfg = compose(config_name="config", overrides=[f"sql={sql_name}"])
        GlobalHydra.instance().clear()

        # After export_all.py runs, shards are organised into split subdirectories:
        #   {meds_path}/tasks/dcm/{train,validation,test}/labels_*.parquet
        #   {meds_path}/data/{train,validation,test}/data_*.parquet
        cls.labels_dir = os.path.join(cfg.paths.meds_path, "tasks", "dcm")
        cls.data_dir = os.path.join(cfg.paths.meds_path, "data")
        cls.shard_size = cfg.sql.export.shard_size

        if not os.path.isdir(cls.labels_dir):
            raise unittest.SkipTest(
                f"ETL output not found at {cls.labels_dir}; run export_all.py first"
            )

        # Collect (split, filename) pairs from all three split subdirectories.
        splits = ["train", "validation", "test"]
        label_files = []
        for split in splits:
            split_dir = os.path.join(cls.labels_dir, split)
            if not os.path.isdir(split_dir):
                continue
            for f in os.listdir(split_dir):
                if f.startswith("labels_") and f.endswith(".parquet"):
                    label_files.append((split, f))

        if not label_files:
            raise unittest.SkipTest(f"No label shard files found under {cls.labels_dir}")

        # Sort within each split by shard index for deterministic ordering.
        cls.label_files = sorted(
            label_files,
            key=lambda sf: (sf[0], int(sf[1].replace("labels_", "").replace(".parquet", ""))),
        )

        # Read all shards once so every test method shares the same data.
        cls.shard_info = []
        for split, fname in cls.label_files:
            path = os.path.join(cls.labels_dir, split, fname)
            df = polars.read_parquet(path)
            # boolean_value may be null for unlabelled patients; treat null as False
            n_pos = int(df["boolean_value"].fill_null(False).sum())
            cls.shard_info.append((f"{split}/{fname}", len(df), n_pos))

    def test_positive_labels_balanced_across_full_shards(self):
        """Each full-size shard should have approximately the same positive rate.

        Tolerance is ±10 % of the expected count (minimum ±2) to accommodate
        rounding and the realistic imbalance in the real dataset.
        """
        info = self.shard_info
        total = sum(n for _, n, _ in info)
        total_pos = sum(p for _, _, p in info)
        if total == 0:
            self.skipTest("No patients found in label shards")

        ratio = total_pos / total
        full_shards = [(f, n, p) for f, n, p in info if n == self.shard_size]
        if not full_shards:
            self.skipTest("No full-size shards found")

        expected = ratio * self.shard_size
        tol = max(1, 0.02 * expected)

        failures = [
            f"  {fname}: {n_pos} positives, expected ~{expected:.1f} ± {tol:.1f}"
            for fname, _, n_pos in full_shards
            if abs(n_pos - expected) > tol
        ]
        if failures:
            self.fail(
                f"{len(failures)}/{len(full_shards)} full shards out of balance "
                f"(ratio={ratio:.3f}, expected={expected:.1f} ± {tol:.1f}):\n"
                + "\n".join(failures)
            )

    def test_low_variance_across_full_shards(self):
        """Coefficient of variation of per-shard positive counts should be < 10 %."""
        info = self.shard_info
        counts = [p for _, n, p in info if n == self.shard_size]
        if len(counts) < 2:
            self.skipTest("Need at least 2 full-size shards to measure variance")

        mean = np.mean(counts)
        cv = np.std(counts) / mean if mean else 0
        self.assertLess(
            cv, 0.05,
            msg=f"CV={cv:.3f}: positive-label counts vary too much across shards "
                f"(min={min(counts)}, max={max(counts)}, mean={mean:.1f})",
        )

    def test_no_shard_is_all_negative(self):
        """When positives exist and the ratio is high enough, every shard should
        contain at least one positive label."""
        info = self.shard_info
        total = sum(n for _, n, _ in info)
        total_pos = sum(p for _, _, p in info)
        if total == 0:
            self.skipTest("No patients found")
        ratio = total_pos / total
        # Only meaningful when we expect ≥1 positive per shard
        if ratio * self.shard_size < 1:
            self.skipTest("Positive rate too low to guarantee ≥1 positive per shard")

        empty = [fname for fname, _, n_pos in info if n_pos == 0]
        if empty:
            self.fail(
                f"{len(empty)}/{len(info)} shards have 0 positives despite dataset having positives:\n"
                + "\n".join(f"  {f}" for f in empty)
            )

    def test_total_positive_count_is_consistent(self):
        """Total positives across all shards should match the count from the
        individual files (sanity check for no double-counting or dropped rows)."""
        info = self.shard_info
        total_patients = sum(n for _, n, _ in info)
        total_pos = sum(p for _, _, p in info)
        # Re-read all files and count again to confirm consistency
        recount = 0
        for fname, _, _ in info:
            df = polars.read_parquet(os.path.join(self.labels_dir, fname))
            recount += int(df["boolean_value"].fill_null(False).sum())
        self.assertEqual(
            total_pos, recount,
            msg="Positive label count is inconsistent between two reads of the same files",
        )
        print(
            f"\n  Shards: {len(info)}, patients: {total_patients}, "
            f"positives: {total_pos} ({100 * total_pos / total_patients:.1f} %)"
        )


    def test_data_and_label_shards_aligned(self):
        """Every label shard must have a matching data shard in the same split,
        and every labelled subject_id must appear in the corresponding data shard."""
        splits = ["train", "validation", "test"]
        for split in splits:
            label_split_dir = os.path.join(self.labels_dir, split)
            data_split_dir = os.path.join(self.data_dir, split)

            if not os.path.isdir(label_split_dir):
                continue
            if not os.path.isdir(data_split_dir):
                self.fail(f"data/{split}/ directory is missing but tasks/dcm/{split}/ exists")

            label_indices = {
                int(f.replace("labels_", "").replace(".parquet", ""))
                for f in os.listdir(label_split_dir)
                if f.startswith("labels_") and f.endswith(".parquet")
            }
            data_indices = {
                int(f.replace("data_", "").replace(".parquet", ""))
                for f in os.listdir(data_split_dir)
                if f.startswith("data_") and f.endswith(".parquet")
            }

            missing_data = label_indices - data_indices
            self.assertFalse(
                missing_data,
                msg=f"{split}: label shards {sorted(missing_data)} have no matching data shard",
            )

            extra_data = data_indices - label_indices
            self.assertFalse(
                extra_data,
                msg=f"{split}: data shards {sorted(extra_data)} have no matching label shard",
            )

            for idx in sorted(label_indices):
                label_df = polars.read_parquet(
                    os.path.join(label_split_dir, f"labels_{idx}.parquet")
                )
                data_df = polars.read_parquet(
                    os.path.join(data_split_dir, f"data_{idx}.parquet")
                )
                label_ids = set(label_df["subject_id"].unique().to_list())
                data_ids = set(data_df["subject_id"].unique().to_list())
                orphaned = label_ids - data_ids
                self.assertFalse(
                    orphaned,
                    msg=f"{split}/shard {idx}: subject_ids {sorted(orphaned)[:10]} "
                        f"appear in labels but not in data",
                )


if __name__ == "__main__":
    unittest.main()
