"""Sanity check: both MEDS 0.1.0 and MEDS 0.4.0 datasets must contain at least
one positive (boolean_value=True) and one negative (boolean_value=False) patient
whose first clinical note appears within each of the standard prediction horizons:

    6-mo  (183 days)
    1-yr  (365 days)
    1.5-yr (548 days)
    2-yr  (730 days)

"First note" is the earliest event row whose text_value is non-null and
non-empty, restricted to events that occur at or before prediction_time.
The delta is (prediction_time − first_note_time).days.

Two complementary coverage windows are checked:

* **Within-horizon** (delta ≤ H): patient has a first note inside the
  observation window [prediction_time − H, prediction_time].  This is the
  window the notes models directly read.

* **Pre-horizon** (delta > H): patient's earliest note falls in the
  historical window (−∞, prediction_time − H).  These notes exist in the
  EHR but lie outside the model's observation window.

Both windows are tested for each horizon and for both positive and negative
patients.  Patients with no prediction_time or no notes before prediction_time
are skipped.

Run with:
    pytest tests/test_note_coverage.py -v
    pytest tests/test_note_coverage.py -v --sql=merative
"""

import os
import unittest
from collections import defaultdict

import polars
from tqdm import tqdm

from structured.data import MEDSDataModule

SPLITS = ["train", "validation", "test"]

# Horizon name → max days from first note to prediction_time
HORIZONS: dict[str, int] = {
    "6-mo":   180,
    "1-yr":   365,
    "1.5-yr": 540,
    "2-yr":   730,
}

DATASET_NAMES = ("v1", "v2")

# Fine-grained delta bands for distribution analysis.
# The "= 730 d" band is intentionally a single point so boundary patients
# are visible separately from those strictly above or below.
# (label, min_days_inclusive, max_days_inclusive)
DELTA_BANDS: list[tuple[str, int, int]] = [
    ("≤ 6 mo",     0,   183),
    ("6–12 mo",  184,   365),
    ("1–1.5 yr", 366,   548),
    ("1.5–2 yr", 549,   729),   # strictly under 730
    ("= 730 d",  730,   730),   # exactly at the 2-yr boundary
    ("2–2.10 yr", 731,   766),   # strictly over 730
    ("2.10-2 yr", 767,   912),
    ("2.5–3 yr", 913,  1095),
    ("> 3 yr",  1096, 99999),
]


def _hydra_cfg(sql_name: str, extra_overrides: list[str] | None = None):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    conf_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "conf"))
    overrides = [f"sql={sql_name}", "model.task=dcm"] + (extra_overrides or [])
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=conf_dir, version_base="1.1"):
        cfg = compose(config_name="config", overrides=overrides)
    GlobalHydra.instance().clear()
    return cfg


def _first_note_delta(patient_data: polars.DataFrame, prediction_time) -> int | None:
    """Return days from earliest pre-prediction note to prediction_time, or None."""
    if "text_value" not in patient_data.columns:
        return None
    notes = patient_data.filter(
        polars.col("text_value").is_not_null()
        & (polars.col("text_value") != "")
        & (polars.col("time") <= prediction_time)
    )
    if notes.height == 0:
        return None
    first_note_time = notes["time"].min()
    if first_note_time is None:
        return None
    delta = prediction_time - first_note_time
    return delta.days


class TestNoteCoverage(unittest.TestCase):
    """Verify that note coverage exists at every horizon for both pos and neg
    patients in both the MEDS 0.1.0 and MEDS 0.4.0 datasets.

    Skipped automatically when either dataset directory is not present.
    """

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options

        sql_name   = _pytest_options.get("sql",    "bjc")
        splits_opt = _pytest_options.get("splits", "test")

        # "all" → aggregate train + validation + test; "test" → held-out only.
        selected_splits: list[str] = (
            ["train", "validation", "test"] if splits_opt == "all" else ["test"]
        )
        # MEDSDataModule attribute for each split name
        _SPLIT_ATTR = {
            "train":      "train_dataset",
            "validation": "val_dataset",
            "test":       "test_dataset",
        }

        cfg_v1 = _hydra_cfg(sql_name, extra_overrides=["model.meds_version=0.1.0"])
        cfg_v2 = _hydra_cfg(sql_name, extra_overrides=["model.meds_version=0.4.0"])

        # Require the test split as a basic gate; other splits are best-effort.
        v1_test_dir = os.path.join(
            cfg_v1.paths.meds_path.replace("meds", "meds_legacy"), "test"
        )
        if not os.path.isdir(v1_test_dir):
            raise unittest.SkipTest(
                f"MEDS 0.1.0 legacy data not found at {v1_test_dir}; "
                f"run the legacy export first"
            )

        v2_test_dir = os.path.join(cfg_v2.paths.meds_path, "data", "test")
        if not os.path.isdir(v2_test_dir):
            raise unittest.SkipTest(
                f"MEDS 0.4.0 data not found at {v2_test_dir}; "
                f"run export_all.py first"
            )

        dm_v1 = MEDSDataModule(cfg_v1)
        dm_v1.prepare_data()
        dm_v2 = MEDSDataModule(cfg_v2)
        dm_v2.prepare_data()

        if next(iter(dm_v1.test_dataset), None) is None:
            raise unittest.SkipTest(f"MEDS 0.1.0 test dataset at {v1_test_dir} is empty")
        if next(iter(dm_v2.test_dataset), None) is None:
            raise unittest.SkipTest(f"MEDS 0.4.0 test dataset at {v2_test_dir} is empty")

        cls.selected_splits = selected_splits

        # ValidPatientMEDSFilter resolves prediction_time for MEDS 0.1.0 controls
        # (who have prediction_time=None in the label file).  If the required
        # cohort/matching-list files are absent we fall back to skipping None.
        from structured.filters import ValidPatientMEDSFilter
        v1_required = [
            cfg_v1.sql.single_diagnosis_patients_path,
            cfg_v1.sql.cohort_control_matching_list_path,
        ]
        v1_flt = (
            ValidPatientMEDSFilter(cfg_v1)
            if all(os.path.exists(p) for p in v1_required)
            else None
        )

        # note_counts[dataset_name][(bool_str, horizon_name)] = patient count
        # within_counts: first note IS inside the observation window (delta ≤ H)
        # pre_counts:    first note is BEFORE the observation window (delta > H)
        within_counts: dict[str, dict[tuple[str, str], int]] = {
            "v1": defaultdict(int),
            "v2": defaultdict(int),
        }
        pre_counts: dict[str, dict[tuple[str, str], int]] = {
            "v1": defaultdict(int),
            "v2": defaultdict(int),
        }
        # delta_band_counts[dataset][(bool_str, band_label)] = patient count
        # Uses DELTA_BANDS for fine-grained distribution including the exact
        # 730-day boundary bucket.
        delta_band_counts: dict[str, dict[tuple[str, str], int]] = {
            "v1": defaultdict(int),
            "v2": defaultdict(int),
        }

        # ── MEDS 0.1.0 pass ──────────────────────────────────────────────────
        for split in selected_splits:
            dataset = getattr(dm_v1, _SPLIT_ATTR[split])
            for item in tqdm(
                dataset,
                desc=f"note coverage [v1 / {split:>10}]",
                unit="patients",
            ):
                if v1_flt is not None:
                    # Run filter to resolve control prediction_time; use original
                    # patient data (uncensored) for the note-delta calculation since
                    # _first_note_delta already clips to <= prediction_time.
                    batch = [{"patient": item["patient"], "label": dict(item["label"])}]
                    result = v1_flt.filter(batch)
                    if result is None:
                        continue
                    prediction_time = result[0]["label"]["prediction_time"]
                else:
                    prediction_time = item["label"]["prediction_time"]
                    if prediction_time is None:
                        continue

                bool_str = "True" if item["label"]["boolean_value"] else "False"
                delta = _first_note_delta(item["patient"], prediction_time)
                if delta is None:
                    continue

                for horizon_name, horizon_days in HORIZONS.items():
                    if delta <= horizon_days:
                        within_counts["v1"][(bool_str, horizon_name)] += 1
                    else:
                        pre_counts["v1"][(bool_str, horizon_name)] += 1
                for band_label, band_min, band_max in DELTA_BANDS:
                    if band_min <= delta <= band_max:
                        delta_band_counts["v1"][(bool_str, band_label)] += 1

        # ── MEDS 0.4.0 pass ──────────────────────────────────────────────────
        for split in selected_splits:
            dataset = getattr(dm_v2, _SPLIT_ATTR[split])
            for item in tqdm(
                dataset,
                desc=f"note coverage [v2 / {split:>10}]",
                unit="patients",
            ):
                prediction_time = item["label"]["prediction_time"]
                if prediction_time is None:
                    continue

                bool_str = "True" if item["label"]["boolean_value"] else "False"
                delta = _first_note_delta(item["patient"], prediction_time)
                if delta is None:
                    continue

                for horizon_name, horizon_days in HORIZONS.items():
                    if delta <= horizon_days:
                        within_counts["v2"][(bool_str, horizon_name)] += 1
                    else:
                        pre_counts["v2"][(bool_str, horizon_name)] += 1
                for band_label, band_min, band_max in DELTA_BANDS:
                    if band_min <= delta <= band_max:
                        delta_band_counts["v2"][(bool_str, band_label)] += 1

        cls.note_counts = within_counts  # kept for backward-compat
        cls.pre_horizon_counts = pre_counts
        cls.delta_band_counts = delta_band_counts

    # ------------------------------------------------------------------
    # Helpers — within-horizon (delta ≤ H)
    # ------------------------------------------------------------------

    def _summary_table(self) -> str:
        header = (
            f"  {'Horizon':<10}"
            + "".join(
                f"  {ds}/{bv:>5}"
                for ds in DATASET_NAMES
                for bv in ("True", "False")
            )
        )
        sep  = "  " + "-" * (10 + len(DATASET_NAMES) * 2 * 12)
        rows = [header, sep]
        for h in HORIZONS:
            row = f"  {h:<10}"
            for ds in DATASET_NAMES:
                for bv in ("True", "False"):
                    row += f"  {self.note_counts[ds].get((bv, h), 0):>9}"
            rows.append(row)
        return "\n".join(rows)

    def _assert_covered(self, horizon_name: str) -> None:
        failures = []
        for ds in DATASET_NAMES:
            for bool_str in ("True", "False"):
                count = self.note_counts[ds].get((bool_str, horizon_name), 0)
                label = "positive" if bool_str == "True" else "negative"
                if count == 0:
                    failures.append(
                        f"  {ds} / {label}: 0 patients have a first note within {horizon_name}"
                    )
        if failures:
            self.fail(
                f"Missing note coverage at {horizon_name}:\n"
                + "\n".join(failures)
                + f"\n\n{self._summary_table()}"
            )

    # ------------------------------------------------------------------
    # Helpers — pre-horizon (delta > H)
    # ------------------------------------------------------------------

    def _pre_horizon_summary_table(self) -> str:
        header = (
            f"  {'Horizon':<10}"
            + "".join(
                f"  {ds}/{bv:>5}"
                for ds in DATASET_NAMES
                for bv in ("True", "False")
            )
        )
        sep  = "  " + "-" * (10 + len(DATASET_NAMES) * 2 * 12)
        rows = [header, sep]
        for h in HORIZONS:
            row = f"  {h:<10}"
            for ds in DATASET_NAMES:
                for bv in ("True", "False"):
                    row += f"  {self.pre_horizon_counts[ds].get((bv, h), 0):>9}"
            rows.append(row)
        return "\n".join(rows)

    def _assert_pre_horizon_covered(
        self,
        horizon_name: str,
        required_datasets: tuple[str, ...] = tuple(DATASET_NAMES),
    ) -> None:
        """Assert ≥1 pos and ≥1 neg patient have a first note strictly before
        the horizon window (i.e., in (−∞, prediction_time − H)).

        Args:
            horizon_name: key in HORIZONS (e.g. "2-yr").
            required_datasets: which datasets to assert against; defaults to all.
                Pass ("v2",) for horizons where v1 is structurally excluded, e.g.
                because the v1 export has a hard 730-day lookback window and
                pre-horizon coverage beyond that is impossible by construction.
        """
        failures = []
        for ds in required_datasets:
            for bool_str in ("True", "False"):
                count = self.pre_horizon_counts[ds].get((bool_str, horizon_name), 0)
                label = "positive" if bool_str == "True" else "negative"
                if count == 0:
                    failures.append(
                        f"  {ds} / {label}: 0 patients have a first note before "
                        f"the {horizon_name} horizon boundary"
                    )
        if failures:
            self.fail(
                f"Missing pre-horizon note coverage at {horizon_name}:\n"
                + "\n".join(failures)
                + f"\n\n{self._pre_horizon_summary_table()}"
            )

    # ------------------------------------------------------------------
    # Within-horizon assertions (delta ≤ H)
    # ------------------------------------------------------------------

    def test_note_coverage_6mo(self):
        """Both datasets must have ≥1 positive and ≥1 negative patient with a
        first note within 6 months of prediction_time."""
        self._assert_covered("6-mo")

    def test_note_coverage_1yr(self):
        """Both datasets must have ≥1 positive and ≥1 negative patient with a
        first note within 1 year of prediction_time."""
        self._assert_covered("1-yr")

    def test_note_coverage_1_5yr(self):
        """Both datasets must have ≥1 positive and ≥1 negative patient with a
        first note within 1.5 years of prediction_time."""
        self._assert_covered("1.5-yr")

    def test_note_coverage_2yr(self):
        """Both datasets must have ≥1 positive and ≥1 negative patient with a
        first note within 2 years of prediction_time."""
        self._assert_covered("2-yr")

    # ------------------------------------------------------------------
    # Pre-horizon assertions (delta > H) — notes before the obs window
    # ------------------------------------------------------------------

    def test_pre_horizon_note_coverage_6mo(self):
        """Both datasets must have ≥1 positive and ≥1 negative patient whose
        first note predates the 6-month observation window, i.e. lies in
        (−∞, prediction_time − 6 mo)."""
        self._assert_pre_horizon_covered("6-mo")

    def test_pre_horizon_note_coverage_1yr(self):
        """Both datasets must have ≥1 positive and ≥1 negative patient whose
        first note predates the 1-year observation window."""
        self._assert_pre_horizon_covered("1-yr")

    def test_pre_horizon_note_coverage_1_5yr(self):
        """Both datasets must have ≥1 positive and ≥1 negative patient whose
        first note predates the 1.5-year observation window."""
        self._assert_pre_horizon_covered("1.5-yr")

    def test_pre_horizon_note_coverage_2yr(self):
        """v2 only: ≥1 positive and ≥1 negative patient whose first note
        predates the 2-year observation window.

        v1 is excluded because the MEDS 0.1.0 export has a hard 730-day
        lookback window (confirmed by test_v1_cohort_boundary_at_730), so
        pre-horizon coverage beyond 730 days is structurally impossible for v1
        regardless of actual patient history.
        """
        self._assert_pre_horizon_covered("2-yr", required_datasets=("v2",))

    # ------------------------------------------------------------------
    # Print summaries
    # ------------------------------------------------------------------

    def test_print_summary(self):
        """Always passes; prints the within-horizon coverage table."""
        splits_label = "+".join(self.selected_splits)
        print(
            f"\n\nNote coverage summary [{splits_label}] "
            f"(patients with first note ≤ horizon):\n{self._summary_table()}"
        )

    def test_print_pre_horizon_summary(self):
        """Always passes; prints the pre-horizon coverage table."""
        splits_label = "+".join(self.selected_splits)
        print(
            f"\n\nPre-horizon note coverage summary [{splits_label}] "
            f"(patients with first note before the horizon boundary):\n"
            f"{self._pre_horizon_summary_table()}"
        )

    # ------------------------------------------------------------------
    # Delta distribution — fine-grained bands incl. exact 730-day bucket
    # ------------------------------------------------------------------

    def _delta_distribution_table(self) -> str:
        """Return a table of patient counts by DELTA_BANDS for all four groups."""
        col_keys = [(ds, bv) for ds in DATASET_NAMES for bv in ("True", "False")]
        col_header = "".join(f"  {ds}/{'pos' if bv == 'True' else 'neg':>5}" for ds, bv in col_keys)
        header = f"  {'Band':<12}" + col_header
        sep    = "  " + "-" * (12 + len(col_keys) * 12)
        rows   = [header, sep]
        for band_label, _, _ in DELTA_BANDS:
            row = f"  {band_label:<12}"
            for ds, bv in col_keys:
                count = self.delta_band_counts[ds].get((bv, band_label), 0)
                row += f"  {count:>9}"
            rows.append(row)
        return "\n".join(rows)

    def test_print_delta_distribution(self):
        """Always passes; prints the first-note delta distribution by fine-grained
        bands, including a dedicated bucket for patients whose first note falls
        exactly on the 730-day (2-year) boundary."""
        splits_label = "+".join(self.selected_splits)
        print(
            f"\n\nFirst-note delta distribution [{splits_label}] "
            f"(days from first note to prediction_time):\n"
            f"{self._delta_distribution_table()}"
        )

    def test_v1_cohort_boundary_at_730(self):
        """Verify that v1 cohort (positive) patients stop at exactly 730 days.

        Passes when:
          • ≥1 positive patient has a first note at exactly delta = 730 ("= 730 d" band)
          • 0 positive patients have a first note at delta > 730 ("2–2.5 yr" and above)

        A hard zero in the '= 730 d' bucket would suggest the 730-day cutoff
        lies elsewhere (check the raw parquet files).  Non-zero counts in the
        '2–2.5 yr' bucket would mean the boundary is NOT at 730 days.
        """
        boundary_count = self.delta_band_counts["v1"].get(("True", "= 730 d"), 0)
        over_count = sum(
            self.delta_band_counts["v1"].get(("True", label), 0)
            for label, lo, _ in DELTA_BANDS if lo > 730
        )
        if boundary_count == 0:
            self.fail(
                f"v1 cohort: 0 positive patients have first note at exactly delta=730.\n"
                f"The 2-year boundary may not be at 730 days, or notes are sparse "
                f"enough that the boundary doesn't show as a point mass.\n\n"
                f"{self._delta_distribution_table()}"
            )
        self.assertEqual(
            over_count, 0,
            msg=(
                f"v1 cohort: {over_count} positive patients have first note at "
                f"delta > 730 days — boundary is not a hard cutoff at 730.\n\n"
                f"{self._delta_distribution_table()}"
            ),
        )


if __name__ == "__main__":
    unittest.main()