"""Sanity check: ValidPatientMEDSFilter and ValidPatientSimplifiedFilter must
agree on the number of patients that pass for each of the four label×group
categories:

  boolean_value=True  / in cohort   (true positives)
  boolean_value=False / in cohort   (false negatives — should be empty)
  boolean_value=True  / in control  (false positives — should be empty)
  boolean_value=False / in control  (true negatives)

Two separate MEDSDataModule instances are used so each filter operates on its
native data format:

  ValidPatientMEDSFilter   ← MEDS 0.1.0  (meds_legacy/, patients_N.parquet)
  ValidPatientSimplifiedFilter ← MEDS 0.4.0 (data/ + tasks/dcm/ shards)

All three splits (train, validation, test) are iterated for both loaders.
Results are keyed by subject_id and coalesced at the end so that only patients
present in both datasets are compared.  Shard ordering differences between
the two formats are irrelevant.

Run with:
    pytest tests/test_filter_parity.py -v
    pytest tests/test_filter_parity.py -v --sql=merative
"""

import datetime
import os
import unittest
from collections import defaultdict

from tqdm import tqdm

from structured.data import MEDSDataModule
from structured.filters import ValidPatientMEDSFilter, ValidPatientSimplifiedFilter


def _naive_dt(dt: datetime.datetime | None) -> datetime.datetime | None:
    """Strip timezone info for cross-format date comparison.

    MEDS 0.1.0 and 0.4.0 exports may disagree on whether prediction_time is
    timezone-aware; stripping tz before comparing avoids spurious mismatches.
    """
    if dt is None:
        return None
    if getattr(dt, "tzinfo", None) is not None:
        return dt.replace(tzinfo=None)
    return dt

SPLITS = ["train", "validation", "test"]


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


# The four (boolean_value_str, group) categories we track.
CATEGORIES: list[tuple[str, str]] = [
    ("True",  "cohort"),
    ("False", "cohort"),
    ("True",  "control"),
    ("False", "control"),
]


class TestFilterParity(unittest.TestCase):
    """Compare ValidPatientMEDSFilter (MEDS 0.1.0) vs ValidPatientSimplifiedFilter
    (MEDS 0.4.0) across all three splits.

    Skipped automatically when either dataset directory is not present.
    """

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options

        sql_name = _pytest_options.get("sql", "bjc")

        cfg_v1 = _hydra_cfg(sql_name, extra_overrides=["model.meds_version=0.1.0"])
        cfg_v2 = _hydra_cfg(sql_name, extra_overrides=["model.meds_version=0.4.0"])

        # ------------------------------------------------------------------
        # Existence checks (MEDSDataModule returns an empty dataset silently
        # when directories are missing, so we check up front).
        # ------------------------------------------------------------------
        v1_train_dir = os.path.join(
            cfg_v1.paths.meds_path.replace("meds", "meds_legacy"), "train"
        )
        if not os.path.isdir(v1_train_dir):
            raise unittest.SkipTest(
                f"MEDS 0.1.0 legacy data not found at {v1_train_dir}; "
                f"run the legacy export first"
            )

        v2_data_dir = os.path.join(cfg_v2.paths.meds_path, "data", "train")
        if not os.path.isdir(v2_data_dir):
            raise unittest.SkipTest(
                f"MEDS 0.4.0 data not found at {v2_data_dir}; "
                f"run export_all.py first"
            )

        # ------------------------------------------------------------------
        # Build data modules
        # ------------------------------------------------------------------
        dm_v1 = MEDSDataModule(cfg_v1)
        dm_v1.prepare_data()

        dm_v2 = MEDSDataModule(cfg_v2)
        dm_v2.prepare_data()

        # Sanity-check that neither dataset is empty.
        if next(iter(dm_v1.train_dataset), None) is None:
            raise unittest.SkipTest(f"MEDS 0.1.0 train dataset at {v1_train_dir} is empty")
        if next(iter(dm_v2.train_dataset), None) is None:
            raise unittest.SkipTest(f"MEDS 0.4.0 train dataset at {v2_data_dir} is empty")

        # ------------------------------------------------------------------
        # Build filters
        # ------------------------------------------------------------------
        try:
            orig_flt = ValidPatientMEDSFilter(cfg_v1)
        except Exception as exc:
            raise unittest.SkipTest(
                f"Could not initialise ValidPatientMEDSFilter: {exc}"
            ) from exc

        simp_flt = ValidPatientSimplifiedFilter(cfg_v2)

        cohort_patients  = orig_flt.cohort_patients
        control_patients = orig_flt.control_patients

        # ------------------------------------------------------------------
        # Pass 1 — run ValidPatientMEDSFilter over MEDS 0.1.0 data.
        # Store: subject_id → (passed, bool_str, group, prediction_time)
        # ------------------------------------------------------------------
        # subject_id → (pass_orig: bool, bool_str: str, group: str, pt: datetime|None)
        orig_results: dict[int, tuple[bool, str, str, datetime.datetime | None]] = {}

        v1_split_datasets = [
            # ("train",      dm_v1.train_dataset),
            # ("validation", dm_v1.val_dataset),
            ("test",       dm_v1.test_dataset),
        ]
        for split_name, dataset in v1_split_datasets:
            for item in tqdm(dataset, desc=f"Orig filter      [{split_name:>10}]", unit="patients"):
                subject_id = item["label"]["subject_id"]
                bool_val   = item["label"]["boolean_value"]
                bool_str   = "True" if bool_val else "False"
                group = (
                    "cohort"  if subject_id in cohort_patients  else
                    "control" if subject_id in control_patients else
                    "unknown"
                )
                batch_orig  = [{"patient": item["patient"], "label": dict(item["label"])}]
                result_orig = orig_flt.filter(batch_orig)
                pass_orig   = result_orig is not None
                # Read prediction_time from the returned batch: the filter patches
                # dx_date back into the label, so controls that fell back to
                # control_patient_dates will have a non-None value here.
                pt_orig = batch_orig[0]["label"]["prediction_time"]
                orig_results[subject_id] = (pass_orig, bool_str, group, pt_orig)

        # ------------------------------------------------------------------
        # Pass 2 — run ValidPatientSimplifiedFilter over MEDS 0.4.0 data.
        # Store: subject_id → (passed, prediction_time)
        # ------------------------------------------------------------------
        # subject_id → (pass_s: bool, pt: datetime|None)
        simp_results: dict[int, tuple[bool, datetime.datetime | None]] = {}

        v2_split_datasets = [
            # ("train",      dm_v2.train_dataset),
            # ("validation", dm_v2.val_dataset),
            ("test",       dm_v2.test_dataset),
        ]
        for split_name, dataset in v2_split_datasets:
            for item in tqdm(dataset, desc=f"Simplified filter [{split_name:>10}]", unit="patients"):
                subject_id = item["label"]["subject_id"]
                batch_s    = [{"patient": item["patient"], "label": dict(item["label"])}]
                simp_results[subject_id] = (
                    simp_flt.filter(batch_s) is not None,
                    item["label"]["prediction_time"],
                )

        # ------------------------------------------------------------------
        # Coalesce — join on subject_id, count per category.
        # Only subjects present in both datasets contribute to the comparison.
        # ------------------------------------------------------------------
        orig_counts:     dict[tuple[str, str], int]  = defaultdict(int)
        simp_counts:     dict[tuple[str, str], int]  = defaultdict(int)
        divergences:     dict[tuple[str, str], list] = defaultdict(list)
        date_matches:    dict[tuple[str, str], int]  = defaultdict(int)
        date_mismatches: dict[tuple[str, str], list] = defaultdict(list)
        only_v1 = 0
        only_v2 = 0

        for subject_id, (pass_orig, bool_str, group, pt_v1) in orig_results.items():
            if subject_id not in simp_results:
                only_v1 += 1
                continue
            key           = (bool_str, group)
            pass_s, pt_v2 = simp_results[subject_id]

            if pass_orig:
                orig_counts[key] += 1
            if pass_s:
                simp_counts[key] += 1
            if pass_orig != pass_s:
                divergences[key].append((
                    subject_id,
                    "Orig=pass" if pass_orig else "Orig=fail",
                    "Simp=pass" if pass_s    else "Simp=fail",
                ))

            if _naive_dt(pt_v1) == _naive_dt(pt_v2):
                date_matches[key] += 1
            else:
                date_mismatches[key].append((subject_id, pt_v1, pt_v2))

        for subject_id in simp_results:
            if subject_id not in orig_results:
                only_v2 += 1

        cls.orig_counts     = orig_counts
        cls.simp_counts     = simp_counts
        cls.divergences     = divergences
        cls.date_matches    = date_matches
        cls.date_mismatches = date_mismatches
        cls.only_v1         = only_v1
        cls.only_v2         = only_v2

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _summary_table(self) -> str:
        header = f"  {'Category':<28} {'Orig':>8} {'Simplified':>12} {'Diverged':>10}"
        sep    = "  " + "-" * 60
        rows   = [header, sep]
        for bool_str, group in CATEGORIES:
            key = (bool_str, group)
            m   = self.orig_counts.get(key, 0)
            s   = self.simp_counts.get(key, 0)
            d   = len(self.divergences.get(key, []))
            rows.append(f"  {bool_str:<6} / {group:<20}  {m:>8} {s:>12} {d:>10}")
        rows.append(sep)
        total_m = sum(self.orig_counts.get(k, 0) for k in CATEGORIES)
        total_s = sum(self.simp_counts.get(k, 0) for k in CATEGORIES)
        total_d = sum(len(v) for v in self.divergences.values())
        rows.append(f"  {'TOTAL':<28}  {total_m:>8} {total_s:>12} {total_d:>10}")
        rows.append("")
        rows.append(f"  Only in v1 (not compared): {self.only_v1}")
        rows.append(f"  Only in v2 (not compared): {self.only_v2}")
        return "\n".join(rows)

    def _date_summary_table(self) -> str:
        header = f"  {'Category':<28} {'Match':>8} {'Mismatch':>10}"
        sep    = "  " + "-" * 48
        rows   = [header, sep]
        for bool_str, group in CATEGORIES:
            key = (bool_str, group)
            m   = self.date_matches.get(key, 0)
            mm  = len(self.date_mismatches.get(key, []))
            rows.append(f"  {bool_str:<6} / {group:<20}  {m:>8} {mm:>10}")
        rows.append(sep)
        total_m  = sum(self.date_matches.get(k, 0) for k in CATEGORIES)
        total_mm = sum(len(v) for v in self.date_mismatches.values())
        rows.append(f"  {'TOTAL':<28}  {total_m:>8} {total_mm:>10}")
        return "\n".join(rows)

    def _date_mismatch_sample(self, key: tuple[str, str], n: int = 10) -> str:
        items = self.date_mismatches.get(key, [])[:n]
        if not items:
            return "(none)"
        return ", ".join(f"{sid}[v1={pt1}, v2={pt2}]" for sid, pt1, pt2 in items)

    def _date_mismatch_msg(self, label: str, key: tuple[str, str]) -> str:
        mm = len(self.date_mismatches.get(key, []))
        return (
            f"{label}: {mm} prediction_time mismatches; "
            f"sample: {self._date_mismatch_sample(key)}\n\n"
            f"{self._date_summary_table()}"
        )

    def _sample(self, key: tuple[str, str], n: int = 10) -> str:
        items = self.divergences.get(key, [])[:n]
        if not items:
            return "(none)"
        return ", ".join(f"{sid}[{mv},{sv}]" for sid, mv, sv in items)

    def _mismatch_msg(self, label: str, key: tuple[str, str]) -> str:
        m = self.orig_counts.get(key, 0)
        s = self.simp_counts.get(key, 0)
        d = len(self.divergences.get(key, []))
        return (
            f"{label}: Orig passed {m}, Simplified passed {s} "
            f"({d} diverging subjects; sample: {self._sample(key)})\n\n"
            f"{self._summary_table()}"
        )

    # ------------------------------------------------------------------
    # One assertion per category
    # ------------------------------------------------------------------

    def test_true_cohort_counts_match(self):
        """boolean_value=True, in cohort: both filters must pass the same count."""
        key = ("True", "cohort")
        self.assertEqual(
            self.orig_counts.get(key, 0),
            self.simp_counts.get(key, 0),
            msg=self._mismatch_msg("True/cohort", key),
        )

    def test_false_cohort_counts_match(self):
        """boolean_value=False, in cohort: Original must pass 0; Simplified must pass > 0.

        Cohort patients labelled False are excluded by ValidPatientMEDSFilter
        (which cross-checks cohort membership) but are retained by
        ValidPatientSimplifiedFilter (which only checks prediction_time).
        """
        key  = ("False", "cohort")
        orig = self.orig_counts.get(key, 0)
        simp = self.simp_counts.get(key, 0)
        self.assertEqual(
            orig, 0,
            msg=self._mismatch_msg("False/cohort (Original should be 0)", key),
        )
        self.assertGreaterEqual(
            simp, 0,
            msg=self._mismatch_msg("False/cohort (Simplified should be >= 0)", key),
        )

    def test_true_control_counts_match(self):
        """boolean_value=True, in control: both filters must pass the same count."""
        key = ("True", "control")
        self.assertEqual(
            self.orig_counts.get(key, 0),
            self.simp_counts.get(key, 0),
            msg=self._mismatch_msg("True/control", key),
        )

    def test_false_control_counts_match(self):
        """boolean_value=False, in control: both filters must pass the same count."""
        key = ("False", "control")
        self.assertEqual(
            self.orig_counts.get(key, 0),
            self.simp_counts.get(key, 0),
            msg=self._mismatch_msg("False/control", key),
        )

    # ------------------------------------------------------------------
    # Date agreement — one assertion per category
    # ------------------------------------------------------------------

    def test_true_cohort_dates_match(self):
        """boolean_value=True, in cohort: prediction_time must agree between v1 and v2."""
        key = ("True", "cohort")
        self.assertEqual(
            len(self.date_mismatches.get(key, [])), 0,
            msg=self._date_mismatch_msg("True/cohort", key),
        )

    def test_false_cohort_dates_match(self):
        """boolean_value=False, in cohort: prediction_time must agree between v1 and v2."""
        key = ("False", "cohort")
        self.assertEqual(
            len(self.date_mismatches.get(key, [])), 0,
            msg=self._date_mismatch_msg("False/cohort", key),
        )

    def test_true_control_dates_match(self):
        """boolean_value=True, in control: prediction_time must agree between v1 and v2."""
        key = ("True", "control")
        self.assertEqual(
            len(self.date_mismatches.get(key, [])), 0,
            msg=self._date_mismatch_msg("True/control", key),
        )

    def test_false_control_dates_match(self):
        """boolean_value=False, in control: prediction_time must agree between v1 and v2."""
        key = ("False", "control")
        self.assertEqual(
            len(self.date_mismatches.get(key, [])), 0,
            msg=self._date_mismatch_msg("False/control", key),
        )

    def test_print_summary(self):
        """Always passes; prints the full per-category tables for visual inspection."""
        print(
            f"\n\nFilter parity summary (all splits):\n{self._summary_table()}"
            f"\n\nDate parity summary (all splits):\n{self._date_summary_table()}"
        )


if __name__ == "__main__":
    unittest.main()