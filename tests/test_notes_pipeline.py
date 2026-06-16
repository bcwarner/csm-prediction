"""Sanity checks for the notes pipeline used by NotesSimilarityLightningModule
and CombinedLightningModule.

Tests:
  1. Post-pipeline note survival: after censoring, both pos and neg patients
     must retain at least some notes.  Run with both ValidPatientSimplifiedFilter
     (no external files) and ValidPatientMEDSFilter (the filter used in the paper).
  2. Token budget adherence: tokenized note chunks must not exceed max_tokens;
     also surfaces the character-length vs token-count discrepancy in the
     'single'/'subdivide' chunking strategies.
  3. Note leakage: filtered patient DataFrames must have no text_value rows
     timestamped at or after the censor boundary (future information leakage
     directly into model inputs).
  5. CombinedLightningModule collate integrity: MEDS filters mutate
     batch[0]["patient"] in-place, so a caller holding the original batch
     reference must see the same censored DataFrame — the mechanism that makes
     the two-path collate in CombinedLightningModule correct.

*MEDS4 variants (ValidPatientSimplifiedFilter, no external files required)*
  TestPostPipelineNoteSurvivalMEDS4 — uses ValidPatientSimplifiedFilter
  TestTokenBudgetAdherenceMEDS4     — uses ValidPatientSimplifiedFilter
  TestNoteLeakMEDS4                 — uses ValidPatientSimplifiedFilter

*MEDS1 variants (ValidPatientMEDSFilter, cohort/matching-list files required)*
  TestPostPipelineNoteSurvivalMEDS1 — uses ValidPatientMEDSFilter
  TestTokenBudgetAdherenceMEDS1     — uses ValidPatientMEDSFilter
  TestNoteLeakMEDS1                 — uses ValidPatientMEDSFilter

*Synthetic (no data dependency)*
  TestCombinedCollateIntegrity     — uses SynonymMEDSFilter on synthetic batches

Run with:
    pytest tests/test_notes_pipeline.py -v
    pytest tests/test_notes_pipeline.py -v --sql=merative
"""

import datetime
import os
import unittest
from collections import defaultdict

import polars
from omegaconf import OmegaConf
from tqdm import tqdm

from structured.filters import SynonymMEDSFilter, ValidPatientSimplifiedFilter

# ── shared helpers ─────────────────────────────────────────────────────────────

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


def _load_meds4_cfg_and_dm(sql_name: str):
    """Return (cfg, dm) for MEDS 0.4.0 or raise SkipTest if the test split is absent."""
    from structured.data import MEDSDataModule

    cfg = _hydra_cfg(sql_name, extra_overrides=["model.meds_version=0.4.0"])
    test_dir = os.path.join(cfg.paths.meds_path, "data", "test")
    if not os.path.isdir(test_dir):
        raise unittest.SkipTest(
            f"MEDS 0.4.0 test data not found at {test_dir}; run export_all.py first"
        )
    dm = MEDSDataModule(cfg)
    dm.prepare_data()
    if next(iter(dm.test_dataset), None) is None:
        raise unittest.SkipTest(f"MEDS 0.4.0 test dataset at {test_dir} is empty")
    return cfg, dm


def _load_meds1_cfg_and_dm(sql_name: str):
    """Return (cfg, dm) for MEDS 0.1.0 or raise SkipTest if the test split is absent."""
    from structured.data import MEDSDataModule

    cfg = _hydra_cfg(sql_name, extra_overrides=["model.meds_version=0.1.0"])
    test_dir = os.path.join(cfg.paths.meds_path.replace("meds", "meds_legacy"), "test")
    if not os.path.isdir(test_dir):
        raise unittest.SkipTest(
            f"MEDS 0.1.0 test data not found at {test_dir}; run the legacy export first"
        )
    dm = MEDSDataModule(cfg)
    dm.prepare_data()
    if next(iter(dm.test_dataset), None) is None:
        raise unittest.SkipTest(f"MEDS 0.1.0 test dataset at {test_dir} is empty")
    return cfg, dm


def _try_make_valid_patient_filter(cfg):
    """Instantiate ValidPatientMEDSFilter or raise SkipTest if required files are absent."""
    from structured.filters import ValidPatientMEDSFilter

    required = [
        cfg.sql.single_diagnosis_patients_path,
        cfg.sql.cohort_control_matching_list_path,
    ]
    for path in required:
        if not os.path.exists(path):
            raise unittest.SkipTest(
                f"ValidPatientMEDSFilter required file not found: {path}"
            )
    return ValidPatientMEDSFilter(cfg)


def _timedelta_upper(cfg) -> datetime.timedelta:
    kwargs = {k: v for k, v in OmegaConf.to_container(cfg.horizon.upper).items() if v is not None}
    return datetime.timedelta(**kwargs)


# ── shared scanning logic ──────────────────────────────────────────────────────

def _scan_note_survival(dataset, flt, n_patients: int) -> dict[str, dict[str, int]]:
    """Return stats[label]["with_notes" | "without_notes"] across up to n_patients."""
    stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"with_notes": 0, "without_notes": 0}
    )
    for i, item in enumerate(tqdm(
        dataset,
        desc=f"note survival [{type(flt).__name__}]",
        unit="patients",
        total=n_patients,
    )):
        if i >= n_patients:
            break
        label_key = "pos" if item["label"]["boolean_value"] else "neg"
        batch = [{"patient": item["patient"], "label": dict(item["label"])}]
        result = flt.filter(batch)
        if result is None:
            continue
        patient_data = result[0]["patient"]
        if "text_value" not in patient_data.columns:
            stats[label_key]["without_notes"] += 1
            continue
        has_notes = (
            patient_data
            .filter(
                polars.col("text_value").is_not_null()
                & (polars.col("text_value") != "")
            )
            .height > 0
        )
        stats[label_key]["with_notes" if has_notes else "without_notes"] += 1
    return stats


def _scan_token_budget(dataset, flt, tokenizer, max_tokens: int, n_patients: int):
    """Return (by_note_over_budget, char_token_ratios, n_notes_total).

    by_note_over_budget: list of (subject_id, chunk_idx, n_tokens) that exceed
    max_tokens after HF max_length truncation (by_note strategy).
    char_token_ratios: sorted list of chars-per-token ratios for all notes.
    """
    by_note_over_budget: list[tuple] = []
    char_token_ratios: list[float] = []
    n_notes_total = 0

    for i, item in enumerate(tqdm(
        dataset,
        desc=f"token budget [{type(flt).__name__}]",
        unit="patients",
        total=n_patients,
    )):
        if i >= n_patients:
            break
        batch = [{"patient": item["patient"], "label": dict(item["label"])}]
        result = flt.filter(batch)
        if result is None:
            continue
        patient_data = result[0]["patient"]
        subject_id = item["label"]["subject_id"]
        if "text_value" not in patient_data.columns:
            continue
        notes = [
            row["text_value"]
            for row in patient_data.iter_rows(named=True)
            if row.get("text_value") and len(row["text_value"]) > 0
        ]
        for j, note in enumerate(notes):
            n_notes_total += 1
            raw = tokenizer(note, return_tensors="pt", truncation=False)["input_ids"]
            n_tokens = raw.size(1)
            if n_tokens > 0:
                char_token_ratios.append(len(note) / n_tokens)
            truncated = tokenizer(
                note, return_tensors="pt", max_length=max_tokens, truncation=True
            )["input_ids"]
            if truncated.size(1) > max_tokens:
                by_note_over_budget.append((subject_id, j, truncated.size(1)))

    return by_note_over_budget, sorted(char_token_ratios), n_notes_total


def _scan_note_leak(dataset, flt, upper_td: datetime.timedelta, n_patients: int | None = None):
    """Return (note_leaks, n_checked, n_with_notes).

    note_leaks: list of (subject_id, censor_before, leaked_times[:3]).
    n_patients: cap on patients to scan (None = full dataset).
    """
    note_leaks: list[tuple] = []
    n_checked = 0
    n_with_notes = 0

    for i, item in enumerate(tqdm(
        dataset,
        desc=f"note leak [{type(flt).__name__}]",
        unit="patients",
        total=n_patients,
    )):
        if n_patients is not None and i >= n_patients:
            break
        prediction_time = item["label"]["prediction_time"]
        if prediction_time is None:
            continue
        batch = [{"patient": item["patient"], "label": dict(item["label"])}]
        result = flt.filter(batch)
        if result is None:
            continue
        n_checked += 1
        subject_id = item["label"]["subject_id"]
        patient_data = result[0]["patient"]
        censor_before = prediction_time - upper_td

        if "text_value" not in patient_data.columns:
            continue
        note_rows = patient_data.filter(
            polars.col("text_value").is_not_null()
            & (polars.col("text_value") != "")
        )
        if note_rows.height > 0:
            n_with_notes += 1
        leaked = note_rows.filter(polars.col("time") >= censor_before)
        if leaked.height > 0:
            note_leaks.append((
                subject_id,
                censor_before,
                leaked["time"].to_list()[:3],
            ))

    return note_leaks, n_checked, n_with_notes


# ── base mix-ins (shared assertions) ──────────────────────────────────────────

class _NoteSurvivalAssertions:
    """Assertions shared by both simplified and real-filter survival tests."""

    stats: dict

    def _survival_rate(self, label: str) -> float | None:
        s = self.stats[label]
        total = s["with_notes"] + s["without_notes"]
        return s["with_notes"] / total if total > 0 else None

    def _summary(self) -> str:
        lines = [f"Post-filter note survival rates ({self.__class__.__name__}):"]
        for label in ("pos", "neg"):
            s = self.stats[label]
            total = s["with_notes"] + s["without_notes"]
            pct = 100 * s["with_notes"] / total if total > 0 else float("nan")
            lines.append(f"  {label}: {s['with_notes']}/{total} ({pct:.1f}%)")
        return "\n".join(lines)

    def test_positive_patients_have_notes_after_filtering(self):
        rate = self._survival_rate("pos")
        if rate is None:
            self.skipTest("No positive patients found in the sampled train split")  # type: ignore[attr-defined]
        self.assertGreater(rate, 0.0,  # type: ignore[attr-defined]
            f"0% of positive patients have notes after filtering.\n{self._summary()}")

    def test_negative_patients_have_notes_after_filtering(self):
        rate = self._survival_rate("neg")
        if rate is None:
            self.skipTest("No negative patients found in the sampled train split")  # type: ignore[attr-defined]
        self.assertGreater(rate, 0.0,  # type: ignore[attr-defined]
            f"0% of negative patients have notes after filtering.\n{self._summary()}")

    def test_print_survival_summary(self):
        print(f"\n\n{self._summary()}")


class _TokenBudgetAssertions:
    """Assertions shared by both simplified and real-filter token-budget tests."""

    by_note_over_budget: list
    char_token_ratios: list
    n_notes_total: int
    MAX_TOKENS: int
    TOKENIZER_NAME: str

    def _percentile(self, p: float) -> float:
        if not self.char_token_ratios:
            return float("nan")
        idx = int(len(self.char_token_ratios) * p / 100)
        return self.char_token_ratios[min(idx, len(self.char_token_ratios) - 1)]

    def test_by_note_chunks_within_budget(self):
        if self.n_notes_total == 0:
            self.skipTest("No notes found after filtering")  # type: ignore[attr-defined]
        self.assertEqual(  # type: ignore[attr-defined]
            len(self.by_note_over_budget), 0,
            msg=(
                f"{len(self.by_note_over_budget)} chunks exceed {self.MAX_TOKENS} tokens "
                f"even after max_length truncation:\n"
                + "\n".join(
                    f"  subject={s}, chunk={c}, n_tokens={n}"
                    for s, c, n in self.by_note_over_budget[:10]
                )
            ),
        )

    def test_char_to_token_ratio_documented(self):
        if not self.char_token_ratios:
            self.skipTest("No notes found to analyze")  # type: ignore[attr-defined]
        median = self._percentile(50)
        p25 = self._percentile(25)
        p75 = self._percentile(75)
        self.assertGreater(median, 2.0,  # type: ignore[attr-defined]
            f"Median chars/token {median:.1f} is implausibly low — tokenizer issue?")
        self.assertLess(median, 10.0,  # type: ignore[attr-defined]
            f"Median chars/token {median:.1f} is implausibly high — tokenizer issue?")
        print(
            f"\n\nChars-per-token for {self.n_notes_total} clinical notes "
            f"({self.TOKENIZER_NAME}, {self.__class__.__name__}):\n"
            f"  p25={p25:.1f}  median={median:.1f}  p75={p75:.1f}\n"
            f"\n"
            f"  Implication for 'single'/'subdivide' chunking strategies:\n"
            f"  `len(text) > max_position_embeddings` compares characters against\n"
            f"  a token count — the clip fires ~{median:.1f}x too late.\n"
            f"  For max_position_embeddings=4096 the clip triggers only at\n"
            f"  ~{int(4096 * median):,} characters; the tokenizer's own\n"
            f"  max_length truncation is the real guard."
        )


class _NoteLeakAssertions:
    """Assertions shared by both simplified and real-filter leak tests."""

    note_leaks: list
    n_patients_checked: int
    n_patients_with_notes: int

    def test_no_future_notes_in_filtered_data(self):
        if self.note_leaks:
            lines = [
                f"{len(self.note_leaks)}/{self.n_patients_checked} patients "
                f"have note leakage into model inputs ({self.__class__.__name__}):"
            ]
            for sid, cb, times in self.note_leaks[:10]:
                lines.append(f"  subject={sid}  censor_before={cb}  leaked_times={times}")
            if len(self.note_leaks) > 10:
                lines.append(f"  … and {len(self.note_leaks) - 10} more")
            self.fail("\n".join(lines))  # type: ignore[attr-defined]

    def test_print_leak_summary(self):
        print(
            f"\n\nNote leakage check — {self.__class__.__name__} "
            f"({self.n_patients_checked} patients, "
            f"{self.n_patients_with_notes} with notes):\n"
            f"  Patients with leaked notes: {len(self.note_leaks)}"
        )


# ── Test 1: Post-pipeline note survival (simplified) ──────────────────────────

class TestPostPipelineNoteSurvivalMEDS4(_NoteSurvivalAssertions, unittest.TestCase):
    """After ValidPatientSimplifiedFilter censors each patient's record, both
    positive and negative patients must retain at least one note.

    Uses ValidPatientSimplifiedFilter (MEDS 0.4.0 approach — no external
    patient-list files needed).  See TestPostPipelineNoteSurvivalMEDS1 for the
    ValidPatientMEDSFilter variant.
    """
    N_PATIENTS = 2000

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options
        sql_name = _pytest_options.get("sql", "bjc")
        cfg, dm = _load_meds4_cfg_and_dm(sql_name)
        cls.stats = _scan_note_survival(dm.test_dataset, ValidPatientSimplifiedFilter(cfg), cls.N_PATIENTS)


# ── Test 1 (MEDS1): Post-pipeline note survival (ValidPatientMEDSFilter) ──────

class TestPostPipelineNoteSurvivalMEDS1(_NoteSurvivalAssertions, unittest.TestCase):
    """Same as TestPostPipelineNoteSurvivalMEDS4 but uses ValidPatientMEDSFilter
    with MEDS 0.1.0 data — the actual filter applied during training and
    evaluation for the paper.

    Skipped automatically when the MEDS 0.1.0 data or cohort / matching-list
    parquet files are absent.
    """
    N_PATIENTS = 500

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options
        sql_name = _pytest_options.get("sql", "bjc")
        cfg, dm = _load_meds1_cfg_and_dm(sql_name)
        flt = _try_make_valid_patient_filter(cfg)
        cls.stats = _scan_note_survival(dm.test_dataset, flt, cls.N_PATIENTS)


# ── Test 2 (MEDS4): Token budget adherence (ValidPatientSimplifiedFilter) ─────

class TestTokenBudgetAdherenceMEDS4(_TokenBudgetAssertions, unittest.TestCase):
    """Tokenized note chunks must not exceed max_tokens.

    Uses bert-base-uncased as a lightweight reference tokenizer and
    ValidPatientSimplifiedFilter (MEDS 0.4.0).  See TestTokenBudgetAdherenceMEDS1
    for the ValidPatientMEDSFilter variant.
    """
    TOKENIZER_NAME = "bert-base-uncased"
    MAX_TOKENS = 512
    N_PATIENTS = 300

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options
        from transformers import AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(cls.TOKENIZER_NAME)
        except Exception as e:
            raise unittest.SkipTest(f"Could not load {cls.TOKENIZER_NAME}: {e}")

        sql_name = _pytest_options.get("sql", "bjc")
        cfg, dm = _load_meds4_cfg_and_dm(sql_name)
        cls.by_note_over_budget, cls.char_token_ratios, cls.n_notes_total = (
            _scan_token_budget(dm.test_dataset, ValidPatientSimplifiedFilter(cfg), tokenizer, cls.MAX_TOKENS, cls.N_PATIENTS)
        )


# ── Test 2 (MEDS1): Token budget adherence (ValidPatientMEDSFilter) ──────────

class TestTokenBudgetAdherenceMEDS1(_TokenBudgetAssertions, unittest.TestCase):
    """Same as TestTokenBudgetAdherenceMEDS4 but uses ValidPatientMEDSFilter
    (MEDS 0.1.0 cohort/control matching lists).

    Skipped automatically when the cohort / matching-list parquet files are absent.
    """
    TOKENIZER_NAME = "bert-base-uncased"
    MAX_TOKENS = 512
    N_PATIENTS = 300

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options
        from transformers import AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(cls.TOKENIZER_NAME)
        except Exception as e:
            raise unittest.SkipTest(f"Could not load {cls.TOKENIZER_NAME}: {e}")

        sql_name = _pytest_options.get("sql", "bjc")
        cfg, dm = _load_meds1_cfg_and_dm(sql_name)
        flt = _try_make_valid_patient_filter(cfg)
        cls.by_note_over_budget, cls.char_token_ratios, cls.n_notes_total = (
            _scan_token_budget(dm.test_dataset, flt, tokenizer, cls.MAX_TOKENS, cls.N_PATIENTS)
        )


# ── Test 3 (MEDS4): Note leakage (ValidPatientSimplifiedFilter) ──────────────

class TestNoteLeakMEDS4(_NoteLeakAssertions, unittest.TestCase):
    """No text_value row in the filtered patient DataFrame may have a timestamp
    at or after the censor boundary.

    Uses ValidPatientSimplifiedFilter (MEDS 0.4.0).  See TestNoteLeakMEDS1 for
    the ValidPatientMEDSFilter variant.

    Complements test_censoring.py (which covers all event types) by specifically
    targeting the text_value rows that NotesSimilarityLightningModule reads.
    """

    N_PATIENTS = 2000  # cap for speed; set to None for full-dataset scan

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options
        sql_name = _pytest_options.get("sql", "bjc")
        cfg, dm = _load_meds4_cfg_and_dm(sql_name)
        upper_td = _timedelta_upper(cfg)
        leaks, n_checked, n_with_notes = _scan_note_leak(
            dm.test_dataset, ValidPatientSimplifiedFilter(cfg), upper_td, cls.N_PATIENTS
        )
        if n_checked == 0:
            raise unittest.SkipTest(
                "No patients with a valid prediction_time found in test split"
            )
        cls.note_leaks = leaks
        cls.n_patients_checked = n_checked
        cls.n_patients_with_notes = n_with_notes


# ── Test 3 (MEDS1): Note leakage (ValidPatientMEDSFilter) ────────────────────

class TestNoteLeakMEDS1(_NoteLeakAssertions, unittest.TestCase):
    """Same as TestNoteLeakMEDS4 but uses ValidPatientMEDSFilter (MEDS 0.1.0
    cohort/control matching lists) — the filter applied during training and
    evaluation for the paper.

    Skipped automatically when the cohort / matching-list parquet files are absent.
    """

    N_PATIENTS = 2000  # cap for speed; set to None for full-dataset scan

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options
        sql_name = _pytest_options.get("sql", "bjc")
        cfg, dm = _load_meds1_cfg_and_dm(sql_name)
        flt = _try_make_valid_patient_filter(cfg)
        upper_td = _timedelta_upper(cfg)
        leaks, n_checked, n_with_notes = _scan_note_leak(dm.test_dataset, flt, upper_td, cls.N_PATIENTS)
        if n_checked == 0:
            raise unittest.SkipTest(
                "No patients with a valid prediction_time found in test split"
            )
        cls.note_leaks = leaks
        cls.n_patients_checked = n_checked
        cls.n_patients_with_notes = n_with_notes


# ── Test 5: CombinedLightningModule collate integrity ─────────────────────────

class TestCombinedCollateIntegrity(unittest.TestCase):
    """CombinedLightningModule.collate calls super().collate(batch) for the text
    path and then _collate_no_filter(batch, labels) for the EHR path — both
    using the same original `batch` reference.

    Correctness relies on MEDS filters mutating batch[0]["patient"] in-place
    (via dict key assignment), so the EHR path sees the already-censored
    DataFrame even though it holds the original reference.

    These tests use synthetic data and SynonymMEDSFilter (minimal deps) to
    verify the mutation contract without loading any large models.
    """

    FILTERED_CODES = {"SNOMED/75467001", "SNOMED/65260001", "SNOMED/1156963006"}

    @classmethod
    def _make_filter(cls) -> SynonymMEDSFilter:
        cfg = OmegaConf.create({"model": {}, "filters": {}})
        return SynonymMEDSFilter(cfg)

    @classmethod
    def _make_batch(
        cls,
        codes: list[str],
        text_values: list[str | None] | None = None,
    ) -> list[dict]:
        base_time = datetime.datetime(2019, 1, 1)
        n = len(codes)
        rows = {
            "time": [base_time + datetime.timedelta(days=i * 30) for i in range(n)],
            "code": codes,
            "numeric_value": [None] * n,
            "text_value": text_values if text_values is not None else [None] * n,
        }
        label = {
            "subject_id": 99999,
            "boolean_value": False,
            "prediction_time": datetime.datetime(2022, 1, 1),
        }
        return [{"patient": polars.DataFrame(rows), "label": label}]

    # ── 5a: mutation propagates to original reference ─────────────────────────

    def test_filter_mutates_patient_via_original_reference(self):
        """After filter.filter(batch), the mutated patient DataFrame must be
        visible through the original batch reference — not just through the
        returned value."""
        flt = self._make_filter()
        batch = self._make_batch(
            codes=["SNOMED/75467001", "CODE/normal"],
            text_values=["some note", "another note"],
        )
        original_ref = batch

        result = flt.filter(batch)

        self.assertIsNotNone(result, "Filter should not reject this synthetic patient")
        self.assertIs(original_ref, result,
            "filter() must return the same list object, not a copy")
        self.assertIs(original_ref[0], result[0],
            "filter() must return the same dict object, not a copy")

        remaining_codes = original_ref[0]["patient"]["code"].to_list()
        self.assertNotIn("SNOMED/75467001", remaining_codes,
            "Filtered code must not be visible via original batch reference")
        self.assertIn("CODE/normal", remaining_codes,
            "Non-filtered code must still be present via original batch reference")

    # ── 5b: both paths see the same filtered DataFrame ────────────────────────

    def test_both_paths_see_identical_filtered_data(self):
        """Simulate what CombinedLightningModule.collate does:
          - text path:  result = flt.filter(batch)      → result[0]["patient"]
          - EHR  path:  _collate_no_filter(batch, ...)  → batch[0]["patient"]
        Both must be the same object.
        """
        flt = self._make_filter()
        batch = self._make_batch(codes=["SNOMED/75467001", "CODE/keep", "SNOMED/65260001"])

        text_path_result = flt.filter(batch)
        self.assertIsNotNone(text_path_result)

        text_path_df = text_path_result[0]["patient"]
        ehr_path_df = batch[0]["patient"]

        self.assertIs(text_path_df, ehr_path_df,
            "Text-path and EHR-path patient DataFrames must be the same object")
        self.assertEqual(text_path_df["code"].to_list(), ehr_path_df["code"].to_list(),
            "Code lists must be identical between text and EHR paths")

    # ── 5c: chained filters all propagate ────────────────────────────────────

    def test_chained_filters_all_propagate_to_original_reference(self):
        """Multiple filters applied in sequence (as in meds_filters) must each
        accumulate on the original batch reference."""
        flt1 = self._make_filter()
        flt2 = self._make_filter()

        batch = self._make_batch(
            codes=["SNOMED/75467001", "CODE/a", "SNOMED/65260001", "CODE/b"],
        )
        original_ref = batch

        batch = flt1.filter(batch)
        self.assertIsNotNone(batch)
        batch = flt2.filter(batch)
        self.assertIsNotNone(batch)

        remaining = original_ref[0]["patient"]["code"].to_list()
        self.assertNotIn("SNOMED/75467001", remaining)
        self.assertNotIn("SNOMED/65260001", remaining)
        self.assertIn("CODE/a", remaining)
        self.assertIn("CODE/b", remaining)

    # ── 5d: no-notes patient produces empty text path ─────────────────────────

    def test_no_notes_produces_empty_text_path(self):
        """A patient with no text_value rows should yield no notes for the text
        path while the EHR path retains all (non-synonym) events."""
        flt = self._make_filter()
        batch = self._make_batch(
            codes=["CODE/vitals", "CODE/labs", "CODE/diagnosis"],
            text_values=[None, None, None],
        )

        result = flt.filter(batch)
        self.assertIsNotNone(result)

        patient_data = result[0]["patient"]

        if "text_value" in patient_data.columns:
            note_rows = patient_data.filter(
                polars.col("text_value").is_not_null()
                & (polars.col("text_value") != "")
            )
            self.assertEqual(note_rows.height, 0,
                "Patient with no text_value rows should have 0 note rows after filtering")

        self.assertEqual(patient_data.height, 3,
            "EHR path must retain all 3 non-synonym events even when notes are absent")


# ── Test 6: CombinedLightningModule censoring integrity ───────────────────────

class TestCombinedCollateCensoringIntegrity(unittest.TestCase):
    """Verify that time-based censoring filters propagate correctly through
    CombinedLightningModule's two-path collate pattern.

    CombinedLightningModule.collate does:
        _, labels, transformer_tokens = super().collate(batch)   # NotesConcatLightningModule
        col_batch, _                  = super()._collate_no_filter(batch, labels)

    NotesConcatLightningModule.collate runs each filter in self.meds_filters;
    ValidPatientSimplifiedFilter (and ValidPatientMEDSFilter) do:
        batch[0]["patient"] = filtered_data
    This mutates the dict in-place.  The subsequent _collate_no_filter call
    reads batch[0]["patient"] from the *same* dict object, so it must see the
    censored DataFrame — not the original uncensored one.

    All tests are synthetic (OmegaConf config + polars DataFrame; no external
    files, no GPU, no pretrained models required).
    """

    @classmethod
    def _make_cfg(cls, upper_days: int = 365, lower_days: int | None = None):
        """Minimal OmegaConf config understood by ValidPatientSimplifiedFilter."""
        return OmegaConf.create({
            "horizon": {
                "upper": {"days": upper_days},
                "lower": {"days": lower_days},
            }
        })

    @classmethod
    def _make_batch(
        cls,
        prediction_time,
        times_and_codes: list[tuple],
        text_values: list[str | None] | None = None,
    ) -> list[dict]:
        """Build a minimal synthetic batch with events at the given timestamps."""
        n = len(times_and_codes)
        times, codes = zip(*times_and_codes)
        rows = {
            "time":          list(times),
            "code":          list(codes),
            "numeric_value": [None] * n,
            "text_value":    text_values if text_values is not None else [None] * n,
        }
        label = {
            "subject_id":    1,
            "boolean_value": False,
            "prediction_time": prediction_time,
        }
        return [{"patient": polars.DataFrame(rows), "label": label}]

    # ── 6a: uncensored events blocked from EHR path ───────────────────────────

    def test_events_after_censor_before_not_in_ehr_path(self):
        """Events at or after censor_before must NOT be visible via
        batch[0]['patient'] after the filter runs — confirming that
        _collate_no_filter cannot see future events."""
        prediction_time = datetime.datetime(2023, 1, 1)
        upper_days      = 365
        censor_before   = prediction_time - datetime.timedelta(days=upper_days)
        t_inside        = censor_before - datetime.timedelta(days=30)
        t_outside       = censor_before + datetime.timedelta(days=1)

        flt   = ValidPatientSimplifiedFilter(self._make_cfg(upper_days=upper_days))
        batch = self._make_batch(
            prediction_time=prediction_time,
            times_and_codes=[(t_inside, "CODE/inside"), (t_outside, "CODE/outside")],
        )

        result = flt.filter(batch)
        self.assertIsNotNone(result, "Filter must not reject a well-formed synthetic batch")

        # _collate_no_filter reads batch[0]["patient"] — verify it's censored.
        ehr_path_codes = batch[0]["patient"]["code"].to_list()
        self.assertIn("CODE/inside", ehr_path_codes,
            "Event inside the window must survive to _collate_no_filter")
        self.assertNotIn("CODE/outside", ehr_path_codes,
            "Event after censor_before must NOT reach _collate_no_filter via batch ref")

    # ── 6b: future note text blocked from EHR path ────────────────────────────

    def test_note_text_after_censor_before_not_in_ehr_path(self):
        """text_value (note) rows timestamped after censor_before must not
        appear in batch[0]['patient'] — the EHR path must not see future notes."""
        prediction_time = datetime.datetime(2023, 6, 1)
        upper_days      = 365
        censor_before   = prediction_time - datetime.timedelta(days=upper_days)
        t_inside        = censor_before - datetime.timedelta(days=10)
        t_outside       = censor_before + datetime.timedelta(days=5)

        flt   = ValidPatientSimplifiedFilter(self._make_cfg(upper_days=upper_days))
        batch = self._make_batch(
            prediction_time=prediction_time,
            times_and_codes=[(t_inside, "NOTE/before"), (t_outside, "NOTE/after")],
            text_values=["inside note text", "FUTURE note — must be censored"],
        )

        result = flt.filter(batch)
        self.assertIsNotNone(result)

        ehr_df = batch[0]["patient"]
        if "text_value" in ehr_df.columns:
            texts = ehr_df["text_value"].drop_nulls().to_list()
            self.assertIn("inside note text", texts)
            self.assertNotIn("FUTURE note — must be censored", texts,
                "Future note text must not reach _collate_no_filter via batch[0]['patient']")

    # ── 6c: text path and EHR path share the same censored object ────────────

    def test_text_path_and_ehr_path_share_same_object_after_censoring(self):
        """result[0]['patient'] and batch[0]['patient'] must be the exact same
        object — confirming both modality paths are censored identically."""
        prediction_time = datetime.datetime(2023, 1, 1)
        flt   = ValidPatientSimplifiedFilter(self._make_cfg(upper_days=365))
        batch = self._make_batch(
            prediction_time=prediction_time,
            times_and_codes=[(datetime.datetime(2022, 1, 1), "CODE/a")],
        )

        result = flt.filter(batch)
        self.assertIsNotNone(result)

        self.assertIs(
            result[0]["patient"],
            batch[0]["patient"],
            "Text-path (result[0]['patient']) and EHR-path (batch[0]['patient']) "
            "must be the same object — filter must mutate in-place, not copy",
        )

    # ── 6d: lower censor also visible to EHR path ─────────────────────────────

    def test_lower_censor_propagates_to_ehr_path(self):
        """When a lower horizon bound is configured (windowed censoring),
        events before censor_after must also be absent from the EHR path."""
        prediction_time = datetime.datetime(2023, 6, 1)
        upper_days      = 365   # censor_before = prediction_time - 365d
        lower_days      = 730   # censor_after  = prediction_time - 730d

        censor_before = prediction_time - datetime.timedelta(days=upper_days)
        censor_after  = prediction_time - datetime.timedelta(days=lower_days)
        t_in_window   = censor_before - datetime.timedelta(days=10)
        t_too_old     = censor_after  - datetime.timedelta(days=10)

        flt   = ValidPatientSimplifiedFilter(self._make_cfg(upper_days=upper_days, lower_days=lower_days))
        batch = self._make_batch(
            prediction_time=prediction_time,
            times_and_codes=[(t_in_window, "CODE/in"), (t_too_old, "CODE/too_old")],
        )

        result = flt.filter(batch)
        self.assertIsNotNone(result)

        ehr_codes = batch[0]["patient"]["code"].to_list()
        self.assertIn("CODE/in",      ehr_codes, "Event inside window must survive to EHR path")
        self.assertNotIn("CODE/too_old", ehr_codes, "Event before censor_after must not reach EHR path")

    # ── 6e: None prediction_time gates _collate_no_filter ─────────────────────

    def test_none_prediction_time_returns_none_gates_ehr_path(self):
        """ValidPatientSimplifiedFilter returns None when prediction_time is None.
        CombinedLightningModule.collate checks the return value and returns early,
        so _collate_no_filter is never called — this test confirms the gate works."""
        flt   = ValidPatientSimplifiedFilter(self._make_cfg())
        batch = self._make_batch(
            prediction_time=None,
            times_and_codes=[(datetime.datetime(2022, 1, 1), "CODE/a")],
        )

        result = flt.filter(batch)
        self.assertIsNone(result,
            "Filter must return None for prediction_time=None; "
            "collate must not call _collate_no_filter in this case")


if __name__ == "__main__":
    unittest.main()
