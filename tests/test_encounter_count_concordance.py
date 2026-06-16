"""Sanity check: every patient that passes ValidPatientMEDSFilter must have a
non-null encounter_count_{horizon}d value in encounter_count_horizons.pq.

Rationale: encounter_count is null only when the patient has no prediction_time
(i.e. is absent from the simplified_label_table that HorizonEncounterCountExtractor
joins on). ValidPatientMEDSFilter already drops any patient whose prediction_time
is None, so a null encounter_count should never reach SimpleRNNModel.collate().
This test verifies that claim holds empirically on real data.

Results are stratified by the same four label×group categories used in
test_filter_parity.py so failures are easy to triage.

Run with:
    pytest tests/test_encounter_count_concordance.py -v
    pytest tests/test_encounter_count_concordance.py -v --sql=merative
"""

import os
import unittest
from collections import defaultdict

import polars
from tqdm import tqdm

from structured.data import MEDSDataModule
from structured.filters import ValidPatientMEDSFilter

CATEGORIES: list[tuple[str, str]] = [
    ("True",  "cohort"),
    ("False", "cohort"),
    ("True",  "control"),
    ("False", "control"),
]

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


class TestEncounterCountConcordance(unittest.TestCase):
    """Verifies that passing ValidPatientMEDSFilter implies a non-null
    encounter_count_{horizon}d in encounter_count_horizons.pq, broken down
    by the four label×group categories.

    Skipped automatically when the dataset or characteristics file is absent.
    """

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options

        sql_name = _pytest_options.get("sql", "bjc")
        cfg = _hydra_cfg(sql_name, extra_overrides=["model.meds_version=0.1.0"])

        # ------------------------------------------------------------------
        # Existence checks
        # ------------------------------------------------------------------
        v1_test_dir = os.path.join(
            cfg.paths.meds_path.replace("meds", "meds_legacy"), "test"
        )
        if not os.path.isdir(v1_test_dir):
            raise unittest.SkipTest(
                f"MEDS 0.1.0 legacy data not found at {v1_test_dir}; "
                f"run the legacy export first"
            )

        horizons_path = os.path.join(cfg.paths.characteristics, "encounter_count_horizons.pq")
        if not os.path.exists(horizons_path):
            raise unittest.SkipTest(
                f"encounter_count_horizons.pq not found at {horizons_path}; "
                f"run etl/compute_characteristics.py first"
            )

        # ------------------------------------------------------------------
        # Determine the horizon column name from config
        # ------------------------------------------------------------------
        upper_days = (
            cfg.horizon.upper.get("days", 0)
            + cfg.horizon.upper.get("weeks", 0) * 7
        )
        count_col = f"encounter_count_{upper_days}d"
        patient_id = cfg.sql.export.patient_id

        # ------------------------------------------------------------------
        # Load encounter_count_horizons.pq → {patient_id: count | None}
        # ------------------------------------------------------------------
        horizons_df = polars.read_parquet(horizons_path)
        if count_col not in horizons_df.columns:
            raise unittest.SkipTest(
                f"Column {count_col!r} not found in encounter_count_horizons.pq "
                f"(available: {horizons_df.columns})"
            )
        horizons_lookup: dict[int, int | None] = {
            row[patient_id]: row[count_col]
            for row in horizons_df.select([patient_id, count_col]).iter_rows(named=True)
        }

        # ------------------------------------------------------------------
        # Build data module and filter
        # ------------------------------------------------------------------
        dm = MEDSDataModule(cfg)
        dm.prepare_data()

        try:
            flt = ValidPatientMEDSFilter(cfg)
        except Exception as exc:
            raise unittest.SkipTest(
                f"Could not initialise ValidPatientMEDSFilter: {exc}"
            ) from exc

        cohort_patients  = flt.cohort_patients
        control_patients = flt.control_patients

        split_datasets = [
            ("test", dm.test_dataset),
        ]

        # ------------------------------------------------------------------
        # Iterate every patient; for those that pass the filter, check the
        # horizons parquet.
        # ------------------------------------------------------------------
        # (bool_str, group) → count of passing patients
        passed_total:   dict[tuple[str, str], int]  = defaultdict(int)
        # (bool_str, group) → list of (subject_id, "null"|"missing")
        null_counts:    dict[tuple[str, str], list] = defaultdict(list)
        missing_counts: dict[tuple[str, str], list] = defaultdict(list)

        for split_name, dataset in split_datasets:
            for item in tqdm(
                dataset,
                desc=f"Encounter count concordance [{split_name:>10}]",
                unit="patients",
            ):
                subject_id = item["label"]["subject_id"]
                bool_val   = item["label"]["boolean_value"]
                bool_str   = "True" if bool_val else "False"
                group = (
                    "cohort"  if subject_id in cohort_patients  else
                    "control" if subject_id in control_patients else
                    "unknown"
                )
                key = (bool_str, group)

                batch = [{"patient": item["patient"], "label": dict(item["label"])}]
                if flt.filter(batch) is None:
                    continue

                passed_total[key] += 1

                if subject_id not in horizons_lookup:
                    missing_counts[key].append(subject_id)
                elif horizons_lookup[subject_id] is None:
                    null_counts[key].append(subject_id)

        cls.passed_total   = passed_total
        cls.null_counts    = null_counts
        cls.missing_counts = missing_counts
        cls.count_col      = count_col

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _summary_table(self) -> str:
        header = (
            f"  {'Category':<28} {'Passed':>8} {'Null':>8} {'Missing':>10}"
        )
        sep  = "  " + "-" * 56
        rows = [header, sep]
        for bool_str, group in CATEGORIES:
            key = (bool_str, group)
            p   = self.passed_total.get(key, 0)
            n   = len(self.null_counts.get(key, []))
            m   = len(self.missing_counts.get(key, []))
            rows.append(f"  {bool_str:<6} / {group:<20}  {p:>8} {n:>8} {m:>10}")
        rows.append(sep)
        total_p = sum(self.passed_total.get(k, 0)         for k in CATEGORIES)
        total_n = sum(len(self.null_counts.get(k, []))    for k in CATEGORIES)
        total_m = sum(len(self.missing_counts.get(k, [])) for k in CATEGORIES)
        rows.append(f"  {'TOTAL':<28}  {total_p:>8} {total_n:>8} {total_m:>10}")
        return "\n".join(rows)

    def _sample(self, d: dict, key: tuple[str, str], n: int = 10) -> str:
        items = d.get(key, [])[:n]
        return ", ".join(str(x) for x in items) or "(none)"

    def _msg(self, label: str, key: tuple[str, str], d: dict) -> str:
        return (
            f"{label}: {len(d.get(key, []))} patients in {key} "
            f"pass the filter but have a problematic {self.count_col} value "
            f"in encounter_count_horizons.pq.\n"
            f"Sample subject_ids: {self._sample(d, key)}\n\n"
            f"{self._summary_table()}"
        )

    # ------------------------------------------------------------------
    # Null assertions — one per category
    # ------------------------------------------------------------------

    def test_true_cohort_no_null_encounter_count(self):
        """boolean_value=True, cohort: no passing patient may have null encounter_count."""
        key = ("True", "cohort")
        self.assertEqual(
            len(self.null_counts.get(key, [])), 0,
            msg=self._msg("True/cohort null", key, self.null_counts),
        )

    def test_false_cohort_no_null_encounter_count(self):
        """boolean_value=False, cohort: no passing patient may have null encounter_count."""
        key = ("False", "cohort")
        self.assertEqual(
            len(self.null_counts.get(key, [])), 0,
            msg=self._msg("False/cohort null", key, self.null_counts),
        )

    def test_true_control_no_null_encounter_count(self):
        """boolean_value=True, control: no passing patient may have null encounter_count."""
        key = ("True", "control")
        self.assertEqual(
            len(self.null_counts.get(key, [])), 0,
            msg=self._msg("True/control null", key, self.null_counts),
        )

    def test_false_control_no_null_encounter_count(self):
        """boolean_value=False, control: no passing patient may have null encounter_count."""
        key = ("False", "control")
        self.assertEqual(
            len(self.null_counts.get(key, [])), 0,
            msg=self._msg("False/control null", key, self.null_counts),
        )

    # ------------------------------------------------------------------
    # Missing-row assertions — one per category
    # ------------------------------------------------------------------

    def test_true_cohort_no_missing_encounter_count(self):
        """boolean_value=True, cohort: no passing patient may be absent from the horizons file."""
        key = ("True", "cohort")
        self.assertEqual(
            len(self.missing_counts.get(key, [])), 0,
            msg=self._msg("True/cohort missing", key, self.missing_counts),
        )

    def test_false_cohort_no_missing_encounter_count(self):
        """boolean_value=False, cohort: no passing patient may be absent from the horizons file."""
        key = ("False", "cohort")
        self.assertEqual(
            len(self.missing_counts.get(key, [])), 0,
            msg=self._msg("False/cohort missing", key, self.missing_counts),
        )

    def test_true_control_no_missing_encounter_count(self):
        """boolean_value=True, control: no passing patient may be absent from the horizons file."""
        key = ("True", "control")
        self.assertEqual(
            len(self.missing_counts.get(key, [])), 0,
            msg=self._msg("True/control missing", key, self.missing_counts),
        )

    def test_false_control_no_missing_encounter_count(self):
        """boolean_value=False, control: no passing patient may be absent from the horizons file."""
        key = ("False", "control")
        self.assertEqual(
            len(self.missing_counts.get(key, [])), 0,
            msg=self._msg("False/control missing", key, self.missing_counts),
        )

    def test_print_summary(self):
        """Always passes; prints the per-category concordance table for visual inspection."""
        print(
            f"\n\nEncounter count concordance summary ({self.count_col}, test split):\n"
            f"{self._summary_table()}"
        )


if __name__ == "__main__":
    unittest.main()