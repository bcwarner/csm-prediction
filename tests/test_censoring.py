"""Unit test: date censoring removes exactly the right tokens.

For every patient in the test split the filtered patient DataFrame must satisfy:

  1. No event has time >= censor_before
         (censor_before = prediction_time − horizon.upper)

  2. If a lower bound is configured: no non-birth event has time <= censor_after
         (censor_after  = prediction_time − horizon.lower)

  3. The filtered row count equals the count obtained by applying the same
     window predicate directly to the raw patient DataFrame (i.e. the filter
     did not silently drop or duplicate rows).

Two test classes exercise the two dataset formats:

  TestCensoringMEDS4 — MEDS 0.4.0, ValidPatientSimplifiedFilter
  TestCensoringMEDS1 — MEDS 0.1.0, ValidPatientMEDSFilter
                       (requires cohort/matching-list files; skipped otherwise)

The horizon is read from the Hydra config (default: 6-mo), so running with
a different horizon override exercises the windowed case:

    pytest tests/test_censoring.py -v
    pytest tests/test_censoring.py -v --sql=merative
    pytest tests/test_censoring.py -v -k '' -p no:warnings \\
        -- horizon=6-mo-1-yr
"""

import datetime
import os
import unittest

import polars
from omegaconf import OmegaConf
from tqdm import tqdm

from structured.data import MEDSDataModule
from structured.filters import ValidPatientMEDSFilter, ValidPatientSimplifiedFilter

BIRTH_CODES = {"MEDS_BIRTH", "SNOMED/184099003"}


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


def _timedelta_from_cfg(node) -> datetime.timedelta:
    """Convert an OmegaConf horizon node to a timedelta, skipping null values."""
    kwargs = {k: v for k, v in OmegaConf.to_container(node).items() if v is not None}
    return datetime.timedelta(**kwargs)


def _expected_filtered(
    patient_data: polars.DataFrame,
    censor_before: datetime.datetime,
    censor_after: datetime.datetime | None,
) -> polars.DataFrame:
    """Apply the same window logic used by both censoring filters."""
    result = patient_data.filter(polars.col("time") < censor_before)
    if censor_after is not None:
        result = result.filter(
            (polars.col("time") > censor_after)
            | polars.col("code").is_in(list(BIRTH_CODES))
        )
    return result


def _run_censoring_scan(dataset, flt, upper_td, lower_td, desc="censoring check"):
    """Scan *dataset* through *flt*, accumulating censoring violations.

    Returns (upper_violations, lower_violations, count_mismatches, n_checked).
    Each entry is a tuple (subject_id, bound, [bad_times[:5]]) or
    (subject_id, n_orig, n_filtered, n_expected).
    """
    upper_violations = []
    lower_violations = []
    count_mismatches = []
    n_checked = 0

    for item in tqdm(dataset, desc=desc, unit="patients"):
        # Store the raw (unfiltered) patient data before the filter mutates batch.
        raw_patient = item["patient"]
        n_orig = raw_patient.height

        batch = [{"patient": raw_patient.clone(), "label": dict(item["label"])}]
        result = flt.filter(batch)
        if result is None:
            continue

        filtered = result[0]["patient"]
        n_filtered = filtered.height

        # Use the resolved prediction_time written back by the filter
        # (important for MEDS1 controls whose label stores None).
        prediction_time = result[0]["label"]["prediction_time"]
        if prediction_time is None:
            continue

        censor_before = prediction_time - upper_td
        censor_after = (prediction_time - lower_td) if lower_td is not None else None

        subject_id = item["label"]["subject_id"]

        # --- check 1: no event at or after censor_before ---
        bad_upper = filtered.filter(polars.col("time") >= censor_before)
        if bad_upper.height > 0:
            upper_violations.append((
                subject_id,
                censor_before,
                bad_upper["time"].to_list()[:5],
            ))

        # --- check 2: no non-birth event at or before censor_after ---
        if censor_after is not None:
            bad_lower = filtered.filter(
                (polars.col("time") <= censor_after)
                & ~polars.col("code").is_in(list(BIRTH_CODES))
            )
            if bad_lower.height > 0:
                lower_violations.append((
                    subject_id,
                    censor_after,
                    bad_lower["time"].to_list()[:5],
                ))

        # --- check 3: count matches independent expectation ---
        # Re-apply the window predicate to the *original* raw patient frame.
        n_expected = _expected_filtered(raw_patient, censor_before, censor_after).height
        if n_filtered != n_expected:
            count_mismatches.append((subject_id, n_orig, n_filtered, n_expected))

        n_checked += 1

    return upper_violations, lower_violations, count_mismatches, n_checked


# ---------------------------------------------------------------------------
# Shared assertions (mixin — do not inherit from TestCase directly here)
# ---------------------------------------------------------------------------

class _CensoringAssertions:
    """Assertion mix-in shared by TestCensoringMEDS4 and TestCensoringMEDS1."""

    def _violation_msg(self, violations: list, label: str) -> str:
        lines = [f"{len(violations)}/{self.n_checked} patients have {label}:"]
        for sid, bound, times in violations[:10]:
            lines.append(f"  subject={sid}  bound={bound}  times={times}")
        if len(violations) > 10:
            lines.append(f"  … and {len(violations) - 10} more")
        return "\n".join(lines)

    def test_no_events_after_censor_before(self):
        """No filtered event should have time >= censor_before (upper censor)."""
        self.assertEqual(
            len(self.upper_violations), 0,
            msg=self._violation_msg(
                self.upper_violations,
                "events at or after censor_before",
            ),
        )

    def test_no_non_birth_events_before_censor_after(self):
        """No non-birth filtered event should have time <= censor_after (lower censor)."""
        if not self.has_lower:
            self.skipTest("No lower horizon bound in configured horizon")
        self.assertEqual(
            len(self.lower_violations), 0,
            msg=self._violation_msg(
                self.lower_violations,
                "non-birth events at or before censor_after",
            ),
        )

    def test_filtered_count_matches_expected(self):
        """Filtered row count must equal the count from applying the window predicate
        directly — verifying no rows are silently dropped or duplicated."""
        if not self.count_mismatches:
            return
        lines = [f"{len(self.count_mismatches)}/{self.n_checked} patients have wrong filtered count:"]
        for sid, n_o, n_f, n_e in self.count_mismatches[:10]:
            axed   = n_o - n_f
            expect = n_o - n_e
            lines.append(
                f"  subject={sid}: orig={n_o}, filtered={n_f} (axed {axed}), expected={n_e} (should axe {expect})"
            )
        if len(self.count_mismatches) > 10:
            lines.append(f"  … and {len(self.count_mismatches) - 10} more")
        self.fail("\n".join(lines))

    def test_print_summary(self):
        """Always passes; prints a summary of the censoring check."""
        print(
            f"\n\nCensoring check ({self.n_checked} patients in test split):\n"
            f"  upper violations : {len(self.upper_violations)}\n"
            f"  lower violations : {len(self.lower_violations)}"
            f"{'  (lower bound not configured)' if not self.has_lower else ''}\n"
            f"  count mismatches : {len(self.count_mismatches)}"
        )


# ---------------------------------------------------------------------------
# MEDS 0.4.0 — ValidPatientSimplifiedFilter
# ---------------------------------------------------------------------------

class TestCensoringMEDS4(_CensoringAssertions, unittest.TestCase):
    """Verify that ValidPatientSimplifiedFilter censors the correct tokens in
    the MEDS 0.4.0 test split.

    Skipped automatically when the MEDS 0.4.0 test directory is not present.
    """

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options

        sql_name = _pytest_options.get("sql", "bjc")
        cfg = _hydra_cfg(sql_name, extra_overrides=["model.meds_version=0.4.0"])

        # Test split — the canonical evaluation set.
        # To run on train or val instead, swap in dm.train_dataset / dm.val_dataset.
        test_dir = os.path.join(cfg.paths.meds_path, "data", "test")
        if not os.path.isdir(test_dir):
            raise unittest.SkipTest(
                f"MEDS 0.4.0 test data not found at {test_dir}; "
                f"run export_all.py first"
            )

        dm = MEDSDataModule(cfg)
        dm.prepare_data()

        if next(iter(dm.test_dataset), None) is None:
            raise unittest.SkipTest(f"MEDS 0.4.0 test dataset at {test_dir} is empty")

        flt = ValidPatientSimplifiedFilter(cfg)

        upper_td = _timedelta_from_cfg(cfg.horizon.upper)
        has_lower = getattr(cfg.horizon.lower, "days", None) is not None
        lower_td  = _timedelta_from_cfg(cfg.horizon.lower) if has_lower else None

        upper_v, lower_v, count_m, n_checked = _run_censoring_scan(
            dm.test_dataset,      # test split
            # dm.train_dataset,   # train split (uncomment to check training data)
            # dm.val_dataset,     # val split   (uncomment to check validation data)
            flt,
            upper_td,
            lower_td,
            desc="censoring [MEDS4 / test]",
        )

        if n_checked == 0:
            raise unittest.SkipTest(
                "No patients with a valid prediction_time found in MEDS 0.4.0 test split"
            )

        cls.upper_violations = upper_v
        cls.lower_violations = lower_v
        cls.count_mismatches = count_m
        cls.has_lower        = has_lower
        cls.n_checked        = n_checked


# ---------------------------------------------------------------------------
# MEDS 0.1.0 — ValidPatientMEDSFilter
# ---------------------------------------------------------------------------

class TestCensoringMEDS1(_CensoringAssertions, unittest.TestCase):
    """Verify that ValidPatientMEDSFilter censors the correct tokens in the
    MEDS 0.1.0 (legacy) test split.

    Skipped automatically when either the legacy data directory or the
    required cohort/matching-list files are absent.

    Note: MEDS 0.1.0 control patients have prediction_time=None in the label
    file. ValidPatientMEDSFilter resolves their effective prediction_time from
    the cohort_control_matching_list, so we read the resolved value back from
    result[0]["label"]["prediction_time"] rather than item["label"]["prediction_time"].
    """

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options

        sql_name = _pytest_options.get("sql", "bjc")
        cfg = _hydra_cfg(sql_name, extra_overrides=["model.meds_version=0.1.0"])

        # Test split — the canonical evaluation set.
        # To run on train or val instead, swap in dm.train_dataset / dm.val_dataset.
        test_dir = os.path.join(
            cfg.paths.meds_path.replace("meds", "meds_legacy"), "test"
        )
        if not os.path.isdir(test_dir):
            raise unittest.SkipTest(
                f"MEDS 0.1.0 legacy data not found at {test_dir}; "
                f"run the legacy export first"
            )

        # ValidPatientMEDSFilter requires these two cohort files.
        required_files = [
            cfg.sql.single_diagnosis_patients_path,
            cfg.sql.cohort_control_matching_list_path,
        ]
        missing = [p for p in required_files if not os.path.exists(p)]
        if missing:
            raise unittest.SkipTest(
                f"Required cohort file(s) not found: {missing}; "
                f"run the cohort-building pipeline first"
            )

        dm = MEDSDataModule(cfg)
        dm.prepare_data()

        if next(iter(dm.test_dataset), None) is None:
            raise unittest.SkipTest(f"MEDS 0.1.0 test dataset at {test_dir} is empty")

        flt = ValidPatientMEDSFilter(cfg)

        upper_td = _timedelta_from_cfg(cfg.horizon.upper)
        has_lower = getattr(cfg.horizon.lower, "days", None) is not None
        lower_td  = _timedelta_from_cfg(cfg.horizon.lower) if has_lower else None

        upper_v, lower_v, count_m, n_checked = _run_censoring_scan(
            dm.test_dataset,      # test split
            # dm.train_dataset,   # train split (uncomment to check training data)
            # dm.val_dataset,     # val split   (uncomment to check validation data)
            flt,
            upper_td,
            lower_td,
            desc="censoring [MEDS1 / test]",
        )

        if n_checked == 0:
            raise unittest.SkipTest(
                "No patients with a valid prediction_time found in MEDS 0.1.0 test split"
            )

        cls.upper_violations = upper_v
        cls.lower_violations = lower_v
        cls.count_mismatches = count_m
        cls.has_lower        = has_lower
        cls.n_checked        = n_checked


if __name__ == "__main__":
    unittest.main()
