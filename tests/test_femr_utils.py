"""Unit tests for _flat_to_meds_01_patient and the MEDS 0.1.0 → flat → 0.1.0
round-trip used by FEMRLightningModule.

Background
----------
The EHR path in FEMRLightningModule (and CombinedLightningModule) works like:

    MEDS 0.1.0 on disk
      → MEDSDataModule (flat MEDS 0.4.0 polars DataFrame)
      → ValidPatientMEDSFilter (censors in-place, still flat)
      → _flat_to_meds_01_patient  ← this function converts BACK
      → FEMRBatchProcessor.convert_patient

_flat_to_meds_01_patient is the only un-tested step.  Bugs there silently
corrupt every FEMR model input: FEMR accepts whatever dict you give it and
produces wrong embeddings with no error.

TestFlatToMEDS01Patient — synthetic tests, no external files required.
TestFlatToMEDS01RoundTrip — real MEDS 0.1.0 data; skipped if data absent.
  Applies ValidPatientMEDSFilter when cohort files are present; falls back to
  raw (uncensored) patient data when they are not.

Run with:
    pytest tests/test_femr_utils.py -v
    pytest tests/test_femr_utils.py -v --sql=merative
"""

import datetime
import os
import unittest
from collections import Counter

import meds
import polars
from tqdm import tqdm

from structured.models.femr_models import _flat_to_meds_01_patient

# The legacy MEDS 0.1.0 birth code that _flat_to_meds_01_patient must remap.
_LEGACY_BIRTH_CODE = "SNOMED/184099003"
# What it must be remapped TO.
_FEMR_BIRTH_CODE = meds.birth_code  # "MEDS_BIRTH"


# ── shared helpers (mirrors test_notes_pipeline.py) ──────────────────────────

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


# ── synthetic helper ─────────────────────────────────────────────────────────

def _make_patient_df(
    rows: list[dict],
    subject_id: int = 42,
) -> polars.DataFrame:
    """Build a minimal MEDS 0.4.0 flat patient DataFrame.

    Each row dict may contain:
        time          datetime | None
        code          str  (required)
        numeric_value float | None
        text_value    str  | None
    """
    n = len(rows)
    return polars.DataFrame({
        "subject_id":    [subject_id] * n,
        "time":          [r.get("time") for r in rows],
        "code":          [r["code"] for r in rows],
        "numeric_value": [r.get("numeric_value") for r in rows],
        "text_value":    [r.get("text_value") for r in rows],
    })


# ── TestFlatToMEDS01Patient — synthetic ─────────────────────────────────────

class TestFlatToMEDS01Patient(unittest.TestCase):
    """Synthetic unit tests for _flat_to_meds_01_patient.

    Tests every documented contract of the function without touching any
    external files, pretrained models, or GPU.
    """

    T0 = datetime.datetime(2020, 1, 1)
    T1 = datetime.datetime(2020, 6, 1)
    T2 = datetime.datetime(2021, 1, 1)

    # ── structure ──────────────────────────────────────────────────────────

    def test_output_has_patient_id_and_events_keys(self):
        """Result must have exactly 'patient_id' and 'events' at the top level."""
        df = _make_patient_df([{"time": self.T0, "code": "CODE/a"}])
        result = _flat_to_meds_01_patient(df)
        self.assertIn("patient_id", result)
        self.assertIn("events", result)

    def test_each_event_has_time_and_measurements(self):
        """Every event dict must have 'time' and 'measurements' keys."""
        df = _make_patient_df([
            {"time": self.T0, "code": "CODE/a"},
            {"time": self.T1, "code": "CODE/b"},
        ])
        for event in _flat_to_meds_01_patient(df)["events"]:
            self.assertIn("time", event)
            self.assertIn("measurements", event)

    def test_each_measurement_has_code(self):
        """Every measurement dict must have a 'code' key."""
        df = _make_patient_df([{"time": self.T0, "code": "CODE/a"}])
        for event in _flat_to_meds_01_patient(df)["events"]:
            for m in event["measurements"]:
                self.assertIn("code", m)

    # ── patient_id ─────────────────────────────────────────────────────────

    def test_patient_id_matches_subject_id(self):
        """patient_id in result must equal the subject_id column value."""
        df = _make_patient_df([{"time": self.T0, "code": "CODE/a"}], subject_id=99)
        result = _flat_to_meds_01_patient(df)
        self.assertEqual(result["patient_id"], 99)

    # ── event count and ordering ────────────────────────────────────────────

    def test_distinct_timestamps_become_separate_events(self):
        """Each unique timestamp must produce exactly one event."""
        df = _make_patient_df([
            {"time": self.T0, "code": "CODE/a"},
            {"time": self.T1, "code": "CODE/b"},
            {"time": self.T2, "code": "CODE/c"},
        ])
        self.assertEqual(len(_flat_to_meds_01_patient(df)["events"]), 3)

    def test_same_timestamp_rows_merged_into_one_event(self):
        """Two rows at the same time must produce ONE event with TWO measurements.

        This is the critical MEDS 0.1.0 grouping contract: FEMRBatchProcessor
        expects co-occurring codes in a single measurements list, not spread
        across duplicate time-slots.
        """
        df = _make_patient_df([
            {"time": self.T0, "code": "CODE/a"},
            {"time": self.T0, "code": "CODE/b"},   # same timestamp
            {"time": self.T1, "code": "CODE/c"},
        ])
        result = _flat_to_meds_01_patient(df)
        self.assertEqual(len(result["events"]), 2,
            "Two rows at T0 + one row at T1 must yield 2 events, not 3")
        t0_event = result["events"][0]
        self.assertEqual(len(t0_event["measurements"]), 2,
            "Both codes at T0 must appear as measurements in the same event")

    def test_events_sorted_chronologically(self):
        """Output events must be in ascending time order regardless of input order."""
        df = _make_patient_df([
            {"time": self.T2, "code": "CODE/late"},
            {"time": self.T0, "code": "CODE/early"},
            {"time": self.T1, "code": "CODE/mid"},
        ])
        times = [e["time"] for e in _flat_to_meds_01_patient(df)["events"]]
        self.assertEqual(times, sorted(times),
            "Events must be sorted chronologically")

    # ── null-time rows ──────────────────────────────────────────────────────

    def test_null_time_rows_excluded_from_events(self):
        """Rows with time=None (e.g. static facts) must not appear in events."""
        df = _make_patient_df([
            {"time": None,      "code": "CODE/static"},
            {"time": self.T0,   "code": "CODE/timed"},
        ])
        result = _flat_to_meds_01_patient(df)
        self.assertEqual(len(result["events"]), 1)
        codes = [m["code"] for m in result["events"][0]["measurements"]]
        self.assertNotIn("CODE/static", codes)
        self.assertIn("CODE/timed", codes)

    def test_all_null_time_produces_empty_events(self):
        """A patient whose every row has time=None must produce events=[]."""
        df = _make_patient_df([
            {"time": None, "code": "CODE/a"},
            {"time": None, "code": "CODE/b"},
        ])
        result = _flat_to_meds_01_patient(df)
        self.assertEqual(result["events"], [])

    # ── birth code remapping ────────────────────────────────────────────────

    def test_legacy_birth_code_remapped_to_femr_birth_code(self):
        """SNOMED/184099003 must become meds.birth_code ('MEDS_BIRTH') so that
        FEMRBatchProcessor can locate the birth event for age computation."""
        df = _make_patient_df([{"time": self.T0, "code": _LEGACY_BIRTH_CODE}])
        codes = [
            m["code"]
            for e in _flat_to_meds_01_patient(df)["events"]
            for m in e["measurements"]
        ]
        self.assertIn(_FEMR_BIRTH_CODE, codes,
            f"Legacy birth code must be remapped to {_FEMR_BIRTH_CODE!r}")
        self.assertNotIn(_LEGACY_BIRTH_CODE, codes,
            "Legacy birth code must not appear in output after remapping")

    def test_non_birth_codes_not_remapped(self):
        """Codes other than the legacy birth code must pass through unchanged."""
        other_snomed = "SNOMED/44054006"  # type 2 diabetes
        df = _make_patient_df([{"time": self.T0, "code": other_snomed}])
        codes = [
            m["code"]
            for e in _flat_to_meds_01_patient(df)["events"]
            for m in e["measurements"]
        ]
        self.assertEqual(codes, [other_snomed])

    # ── numeric_value field ─────────────────────────────────────────────────

    def test_numeric_value_included_when_non_null(self):
        """A non-null numeric_value must appear in the measurement dict."""
        df = _make_patient_df([{"time": self.T0, "code": "CODE/lab", "numeric_value": 3.14}])
        m = _flat_to_meds_01_patient(df)["events"][0]["measurements"][0]
        self.assertIn("numeric_value", m)
        self.assertAlmostEqual(m["numeric_value"], 3.14)

    def test_numeric_value_excluded_when_null(self):
        """A null numeric_value must NOT produce a 'numeric_value' key —
        FEMRBatchProcessor may not tolerate numeric_value=None."""
        df = _make_patient_df([{"time": self.T0, "code": "CODE/dx", "numeric_value": None}])
        m = _flat_to_meds_01_patient(df)["events"][0]["measurements"][0]
        self.assertNotIn("numeric_value", m,
            "null numeric_value must be omitted from the measurement dict")

    # ── text_value field ────────────────────────────────────────────────────

    def test_text_value_included_when_non_null(self):
        """A non-null text_value must appear in the measurement dict."""
        df = _make_patient_df([{"time": self.T0, "code": "NOTE/op", "text_value": "patient note"}])
        m = _flat_to_meds_01_patient(df)["events"][0]["measurements"][0]
        self.assertIn("text_value", m)
        self.assertEqual(m["text_value"], "patient note")

    def test_text_value_excluded_when_null(self):
        """A null text_value must NOT produce a 'text_value' key."""
        df = _make_patient_df([{"time": self.T0, "code": "CODE/dx", "text_value": None}])
        m = _flat_to_meds_01_patient(df)["events"][0]["measurements"][0]
        self.assertNotIn("text_value", m,
            "null text_value must be omitted from the measurement dict")

    # ── total measurement count ─────────────────────────────────────────────

    def test_total_measurement_count_matches_timed_rows(self):
        """The total number of measurements across all events must equal the
        number of non-null-time rows in the input DataFrame.  Catches events
        being silently split or duplicated."""
        df = _make_patient_df([
            {"time": self.T0, "code": "CODE/a"},
            {"time": self.T0, "code": "CODE/b"},   # same time as previous
            {"time": self.T1, "code": "CODE/c"},
            {"time": None,    "code": "CODE/skip"}, # no time → excluded
        ])
        result = _flat_to_meds_01_patient(df)
        n_meas = sum(len(e["measurements"]) for e in result["events"])
        self.assertEqual(n_meas, 3,  # 3 timed rows
            "Total measurements must equal the number of non-null-time rows")


# ── TestFlatToMEDS01RoundTrip — real MEDS 0.1.0 data ────────────────────────

class TestFlatToMEDS01RoundTrip(unittest.TestCase):
    """Verify that _flat_to_meds_01_patient faithfully round-trips real MEDS 0.1.0
    test patients: no events gained, no events lost, no codes mangled.

    The complete in-production pipeline is:
        MEDS 0.1.0 parquet (meds_legacy/)
        → MEDSDataModule (flat 0.4.0 polars DataFrame)
        → ValidPatientMEDSFilter  [applied here when cohort files present]
        → _flat_to_meds_01_patient  [tested here]
        → FEMRBatchProcessor

    Skipped when the MEDS 0.1.0 test directory is absent.
    """

    N_PATIENTS = 500

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options
        from structured.data import MEDSDataModule
        from structured.filters import ValidPatientMEDSFilter

        sql_name = _pytest_options.get("sql", "bjc")
        cfg = _hydra_cfg(sql_name, extra_overrides=["model.meds_version=0.1.0"])

        test_dir = os.path.join(
            cfg.paths.meds_path.replace("meds", "meds_legacy"), "test"
        )
        if not os.path.isdir(test_dir):
            raise unittest.SkipTest(
                f"MEDS 0.1.0 test data not found at {test_dir}"
            )

        dm = MEDSDataModule(cfg)
        dm.prepare_data()
        if next(iter(dm.test_dataset), None) is None:
            raise unittest.SkipTest("MEDS 0.1.0 test dataset is empty")

        # Apply ValidPatientMEDSFilter when cohort files are available —
        # this is the real pipeline.  Fall back to raw data when files absent.
        required = [
            cfg.sql.single_diagnosis_patients_path,
            cfg.sql.cohort_control_matching_list_path,
        ]
        if all(os.path.exists(p) for p in required):
            flt = ValidPatientMEDSFilter(cfg)
            filter_label = "ValidPatientMEDSFilter"
        else:
            flt = None
            filter_label = "no filter (cohort files absent)"

        # Collect violation tallies across patients.
        event_count_mismatches:   list[tuple] = []  # (subject_id, expected, got)
        meas_count_mismatches:    list[tuple] = []
        missing_codes:            list[tuple] = []  # (subject_id, {missing codes})
        birth_remap_failures:     list[int]   = []  # subject_ids
        order_violations:         list[int]   = []
        n_checked = 0
        n_has_birth = 0

        for i, item in enumerate(tqdm(
            dm.test_dataset,
            desc=f"round-trip [{filter_label}]",
            unit="patients",
            total=cls.N_PATIENTS,
        )):
            if i >= cls.N_PATIENTS:
                break

            subject_id   = item["label"]["subject_id"]
            patient_df   = item["patient"]

            # Optionally apply filter (mirrors real pipeline).
            if flt is not None:
                batch  = [{"patient": patient_df, "label": dict(item["label"])}]
                result = flt.filter(batch)
                if result is None:
                    continue
                patient_df = result[0]["patient"]

            # Expected values from the (possibly filtered) flat DataFrame.
            timed_df = patient_df.filter(polars.col("time").is_not_null())
            if timed_df.height == 0:
                continue  # nothing timed → trivially correct

            expected_n_events = timed_df["time"].n_unique()
            expected_n_meas   = timed_df.height

            # Code set with the birth-code remapping applied.
            raw_codes = timed_df["code"].to_list()
            expected_codes = Counter(
                _FEMR_BIRTH_CODE if c == _LEGACY_BIRTH_CODE else c
                for c in raw_codes
            )
            has_birth = _LEGACY_BIRTH_CODE in raw_codes
            if has_birth:
                n_has_birth += 1

            # Run the conversion.
            try:
                meds01 = _flat_to_meds_01_patient(patient_df)
            except Exception as exc:
                event_count_mismatches.append((subject_id, expected_n_events, f"EXCEPTION: {exc}"))
                n_checked += 1
                continue

            got_events = meds01["events"]
            got_n_events = len(got_events)
            got_n_meas   = sum(len(e["measurements"]) for e in got_events)
            got_codes    = Counter(
                m["code"]
                for e in got_events
                for m in e["measurements"]
            )

            if got_n_events != expected_n_events:
                event_count_mismatches.append((subject_id, expected_n_events, got_n_events))

            if got_n_meas != expected_n_meas:
                meas_count_mismatches.append((subject_id, expected_n_meas, got_n_meas))

            missing = set(expected_codes) - set(got_codes)
            if missing:
                missing_codes.append((subject_id, missing))

            if has_birth:
                codes_flat = set(got_codes.keys())
                if _FEMR_BIRTH_CODE not in codes_flat or _LEGACY_BIRTH_CODE in codes_flat:
                    birth_remap_failures.append(subject_id)

            event_times = [e["time"] for e in got_events]
            if event_times != sorted(event_times):
                order_violations.append(subject_id)

            n_checked += 1

        if n_checked == 0:
            raise unittest.SkipTest("No patients passed the filter in the test split")

        cls.event_count_mismatches = event_count_mismatches
        cls.meas_count_mismatches  = meas_count_mismatches
        cls.missing_codes          = missing_codes
        cls.birth_remap_failures   = birth_remap_failures
        cls.order_violations       = order_violations
        cls.n_checked              = n_checked
        cls.n_has_birth            = n_has_birth
        cls.filter_label           = filter_label

    # ── assertions ──────────────────────────────────────────────────────────

    def _fmt(self, items: list, label: str, show=5) -> str:
        lines = [f"{len(items)}/{self.n_checked} patients have {label}:"]
        for row in items[:show]:
            lines.append(f"  {row}")
        if len(items) > show:
            lines.append(f"  … and {len(items) - show} more")
        return "\n".join(lines)

    def test_event_count_matches_distinct_timestamps(self):
        """len(events) must equal the number of distinct non-null timestamps.

        A mismatch means co-occurring events were either split across duplicate
        time-slots or dropped entirely — both corrupt the FEMR token sequence.
        """
        self.assertEqual(
            len(self.event_count_mismatches), 0,
            msg=self._fmt(self.event_count_mismatches, "wrong event count"),
        )

    def test_measurement_count_matches_timed_rows(self):
        """Total measurements across all events must equal the number of
        non-null-time rows — confirms no rows are dropped or duplicated."""
        self.assertEqual(
            len(self.meas_count_mismatches), 0,
            msg=self._fmt(self.meas_count_mismatches, "wrong measurement count"),
        )

    def test_no_codes_missing_after_round_trip(self):
        """Every code in the flat DataFrame must appear in the MEDS 0.1.0 output
        (accounting for the birth-code remapping).  A missing code means FEMR
        silently operates on an incomplete EHR history."""
        self.assertEqual(
            len(self.missing_codes), 0,
            msg=self._fmt(self.missing_codes, "missing codes in round-trip output"),
        )

    def test_legacy_birth_code_remapped_in_real_data(self):
        """For real patients with a SNOMED/184099003 birth event, the output must
        contain meds.birth_code and must NOT contain SNOMED/184099003."""
        if self.n_has_birth == 0:
            self.skipTest(
                f"No patients with legacy birth code in {self.n_checked} sampled"
            )
        self.assertEqual(
            len(self.birth_remap_failures), 0,
            msg=self._fmt(self.birth_remap_failures, "birth-code remap failures"),
        )

    def test_events_in_chronological_order(self):
        """Events must be sorted by time — FEMR's positional encoding depends on
        temporal order."""
        self.assertEqual(
            len(self.order_violations), 0,
            msg=self._fmt(self.order_violations, "out-of-order events"),
        )

    def test_print_summary(self):
        """Always passes; prints a fidelity summary."""
        print(
            f"\n\nRound-trip fidelity ({self.filter_label}, "
            f"{self.n_checked} patients checked):\n"
            f"  event count mismatches  : {len(self.event_count_mismatches)}\n"
            f"  measurement mismatches  : {len(self.meas_count_mismatches)}\n"
            f"  missing codes           : {len(self.missing_codes)}\n"
            f"  birth-code remap fails  : {len(self.birth_remap_failures)} "
            f"(of {self.n_has_birth} patients with birth event)\n"
            f"  order violations        : {len(self.order_violations)}"
        )


if __name__ == "__main__":
    unittest.main()
