"""Sanity checks on evaluation results parquets.

For every *.parquet in the target results directory the following are verified:

  Shape checks (TestResultsShape):
    1. File is non-empty (row count > 0).
    2. Required columns are present: "id", "labels", "loss", and at least one
       recognised logit column family (logit_0/logit_1 OR clf_logit_0/clf_logit_1).
    3. No duplicate subject IDs within a single results file.
    4. At least one positive (labels==1) and one negative (labels==0) patient.
    5. All logit values are finite (no NaN / ±inf).

  Size-consistency checks (TestResultsConsistency):
    6. Files are grouped into size classes by finding natural gaps in the row-count
       distribution (e.g. EHR-only ≈ 2× notes-only).  Coverage is checked within
       each class: every file must cover at least MIN_COVERAGE_FRACTION of its
       class reference (the largest file in that class).
    7. Positive-label prevalence is within PREVALENCE_TOLERANCE of the class
       reference — catches a model evaluated on a biased patient subset.

By default tests run against paths.results_notes.  To reuse for other result
directories, subclass and set RESULTS_PATH_KEY to "results" or "results_new".

Run with:
    pytest tests/test_results.py -v
    pytest tests/test_results.py -v --sql=merative
"""

import math
import os
import pickle
import sys
import unittest

import polars
import rootutils
from tqdm import tqdm

try:
    from scipy.stats import mannwhitneyu as _mannwhitneyu
    from scipy.stats import spearmanr as _spearmanr
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False

# Ensure the project root is on sys.path so ``structured`` is importable when
# pytest is invoked from any directory.
rootutils.setup_root(
    os.path.join(os.path.dirname(__file__), ".."),
    pythonpath=True,
    cwd=False,
)

# ── Tunables ────────────────────────────────────────────────────────────────

# Within a size class a file must cover at least this fraction of the class
# reference (largest file in the class).
MIN_COVERAGE_FRACTION = 0.80

# Positive prevalence must be within this many pp of the class reference.
PREVALENCE_TOLERANCE = 0.10  # 10 pp

# A row-count ratio > this between adjacent sorted files triggers a new class.
# Set to catch the ~2× gap between EHR-only and notes-only results.
SIZE_CLASS_GAP_FACTOR = 1.40

# Logit column families recognised by the plotting code.
LOGIT_FAMILIES = [
    ("logit_0", "logit_1"),
    ("clf_logit_0", "clf_logit_1"),
]


# ── Helpers ─────────────────────────────────────────────────────────────────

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


def _logit_family(df: polars.DataFrame) -> tuple[str, str] | None:
    """Return the logit column pair present in *df*, or None."""
    cols = set(df.columns)
    for lo, hi in LOGIT_FAMILIES:
        if lo in cols and hi in cols:
            return lo, hi
    return None


def _size_classes(
    tables: dict[str, polars.DataFrame],
    gap_factor: float = SIZE_CLASS_GAP_FACTOR,
) -> list[list[str]]:
    """Partition *tables* into size classes by finding gaps in the sorted
    row-count distribution.

    Files are sorted by row count descending; a new class starts whenever
    consecutive counts differ by more than *gap_factor*.  Returns a list of
    groups (each a list of filenames), largest class first.

    Example with EHR(2000) and notes(1000, 950):
        ratio 2000/1000 = 2.0 > 1.4  → two classes
        → [[EHR], [notesA, notesB]]
    """
    if not tables:
        return []
    sorted_fnames = sorted(tables, key=lambda f: tables[f].height, reverse=True)
    groups: list[list[str]] = [[sorted_fnames[0]]]
    for fname in sorted_fnames[1:]:
        prev_rows = tables[groups[-1][-1]].height
        curr_rows = tables[fname].height
        # Avoid division by zero for empty files
        if curr_rows == 0 or (prev_rows / max(curr_rows, 1)) > gap_factor:
            groups.append([])
        groups[-1].append(fname)
    return groups


# ── Shared base ─────────────────────────────────────────────────────────────

class _ResultsBase(unittest.TestCase):
    """Load all evaluation parquets from a configured results directory.

    Subclass and set RESULTS_PATH_KEY to target a different directory:
        class TestResultsShapeBaselines(_ResultsBase): ...
            RESULTS_PATH_KEY = "results"
    """

    # Override in subclasses to test different result directories.
    RESULTS_PATH_KEY: str = "results_notes"

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options

        sql_name = _pytest_options.get("sql", "bjc")
        cfg = _hydra_cfg(sql_name)

        results_dir = getattr(cfg.paths, cls.RESULTS_PATH_KEY)
        if not os.path.isdir(results_dir):
            raise unittest.SkipTest(
                f"[{cls.RESULTS_PATH_KEY}] directory not found at {results_dir}"
            )

        parquet_files = sorted(
            f for f in os.listdir(results_dir)
            if f.endswith(".parquet")
            and not f.endswith("_attributions.parquet")
            and not f.endswith("_feature_score.parquet")
        )
        if not parquet_files:
            raise unittest.SkipTest(
                f"[{cls.RESULTS_PATH_KEY}] no evaluation parquets in {results_dir}"
            )

        tables: dict[str, polars.DataFrame] = {}
        load_errors: dict[str, str] = {}
        for fname in tqdm(
            parquet_files,
            desc=f"loading [{cls.RESULTS_PATH_KEY}]",
            unit="file",
        ):
            path = os.path.join(results_dir, fname)
            try:
                tables[fname] = polars.read_parquet(path)
            except Exception as exc:  # noqa: BLE001
                load_errors[fname] = str(exc)

        cls.results_dir    = results_dir
        cls.results_key    = cls.RESULTS_PATH_KEY
        cls.tables         = tables
        cls.load_errors    = load_errors
        cls.parquet_files  = parquet_files


# ── Per-file shape checks ────────────────────────────────────────────────────

class TestResultsShape(_ResultsBase):
    """Per-file structural checks on every results parquet in results_notes/."""

    def test_all_files_loadable(self):
        """Every .parquet must be readable by polars."""
        if self.load_errors:
            lines = [
                f"[{self.results_key}] {len(self.load_errors)} file(s) failed to load:"
            ]
            for fname, err in self.load_errors.items():
                lines.append(f"  {fname}: {err}")
            self.fail("\n".join(lines))

    def test_non_empty(self):
        """Each results file must contain at least one row."""
        empties = [f for f, df in self.tables.items() if df.height == 0]
        if empties:
            self.fail(
                f"[{self.results_key}] {len(empties)} empty results file(s):\n"
                + "\n".join(f"  {f}" for f in empties)
            )

    def test_required_columns(self):
        """Each file must have 'id', 'labels', 'loss', and a known logit pair."""
        failures = []
        for fname, df in self.tables.items():
            cols = set(df.columns)
            missing_base = {"id", "labels", "loss"} - cols
            has_logits = _logit_family(df) is not None
            if missing_base or not has_logits:
                parts = []
                if missing_base:
                    parts.append(f"missing base cols {sorted(missing_base)}")
                if not has_logits:
                    parts.append(
                        f"no recognised logit cols (expected one of {LOGIT_FAMILIES})"
                    )
                failures.append(f"  {fname}: {'; '.join(parts)}")
        if failures:
            self.fail(
                f"[{self.results_key}] {len(failures)} file(s) with missing columns:\n"
                + "\n".join(failures)
            )

    def test_no_duplicate_subject_ids(self):
        """No results file should contain duplicate subject IDs."""
        failures = []
        for fname, df in self.tables.items():
            if "id" not in df.columns:
                continue
            n_ids  = df.height
            n_uniq = df["id"].n_unique()
            if n_uniq < n_ids:
                failures.append(
                    f"  {fname}: {n_ids - n_uniq} duplicate ID(s) "
                    f"({n_uniq} unique / {n_ids} rows)"
                )
        if failures:
            self.fail(
                f"[{self.results_key}] {len(failures)} file(s) with duplicate IDs:\n"
                + "\n".join(failures)
            )

    def test_both_labels_present(self):
        """Each file must contain at least one positive and one negative patient."""
        failures = []
        for fname, df in self.tables.items():
            if "labels" not in df.columns:
                continue
            unique_labels = set(df["labels"].unique().to_list())
            if 0 not in unique_labels:
                failures.append(f"  {fname}: no negative patients (labels==0)")
            if 1 not in unique_labels:
                failures.append(f"  {fname}: no positive patients (labels==1)")
        if failures:
            self.fail(
                f"[{self.results_key}] {len(failures)} file(s) missing a label class:\n"
                + "\n".join(failures)
            )

    def test_logits_finite(self):
        """All logit values must be finite (no NaN or ±inf)."""
        failures = []
        for fname, df in self.tables.items():
            pair = _logit_family(df)
            if pair is None:
                continue
            for col in pair:
                series = df[col]
                n_null = series.null_count()
                n_inf  = series.is_infinite().sum() if hasattr(series, "is_infinite") else 0
                n_nan  = series.is_nan().sum()
                bad = n_null + n_inf + n_nan
                if bad > 0:
                    failures.append(
                        f"  {fname} [{col}]: {n_null} null, {n_nan} NaN, {n_inf} inf"
                    )
        if failures:
            self.fail(
                f"[{self.results_key}] non-finite logits in {len(failures)} column(s):\n"
                + "\n".join(failures)
            )

    def test_print_summary(self):
        """Always passes; prints a per-file row/pos/neg count table."""
        lines = [
            f"\n\n[{self.results_key}] Results summary"
            f" ({len(self.tables)} files in {self.results_dir}):",
            f"  {'File':<60}  {'Rows':>6}  {'Pos':>6}  {'Neg':>6}",
            "  " + "-" * 82,
        ]
        for fname in self.parquet_files:
            if fname not in self.tables:
                lines.append(f"  {fname:<60}  [LOAD ERROR]")
                continue
            df = self.tables[fname]
            if "labels" in df.columns:
                n_pos = int((df["labels"] == 1).sum())
                n_neg = int((df["labels"] == 0).sum())
            else:
                n_pos = n_neg = "?"
            lines.append(f"  {fname:<60}  {df.height:>6}  {n_pos:>6}  {n_neg:>6}")
        print("\n".join(lines))


# ── Cross-file size-consistency checks ──────────────────────────────────────

class TestResultsConsistency(_ResultsBase):
    """Cross-file consistency: row counts and prevalence, checked per size class.

    EHR-only models evaluate on every test patient; notes-only / combined
    models skip patients with no notes (roughly half).  _size_classes()
    detects this gap automatically so EHR and notes files are never compared
    against each other.
    """

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()

        if not cls.tables:
            raise unittest.SkipTest(
                f"[{cls.RESULTS_PATH_KEY}] no loadable files; see TestResultsShape"
            )

        cls.size_classes = _size_classes(cls.tables)

    def _class_label(self, idx: int, group: list[str]) -> str:
        ref = max(group, key=lambda f: self.tables[f].height)
        return f"class {idx} (ref={ref}, {self.tables[ref].height} rows)"

    def test_coverage_fraction(self):
        """Within each size class, every file must cover ≥ MIN_COVERAGE_FRACTION
        of the class reference row count — catches partial evaluation runs."""
        failures = []
        for idx, group in enumerate(self.size_classes):
            ref_fname = max(group, key=lambda f: self.tables[f].height)
            ref_rows  = self.tables[ref_fname].height
            min_rows  = math.ceil(ref_rows * MIN_COVERAGE_FRACTION)
            for fname in group:
                if fname == ref_fname:
                    continue
                n = self.tables[fname].height
                if n < min_rows:
                    pct = 100.0 * n / ref_rows if ref_rows else 0
                    failures.append(
                        f"  [{self._class_label(idx, group)}] "
                        f"{fname}: {n} rows ({pct:.1f}%; min {min_rows})"
                    )
        if failures:
            self.fail(
                f"[{self.results_key}] {len(failures)} file(s) below "
                f"{MIN_COVERAGE_FRACTION*100:.0f}% within-class coverage:\n"
                + "\n".join(failures)
            )

    def test_prevalence_consistent(self):
        """Within each size class, positive prevalence must be within
        PREVALENCE_TOLERANCE pp of the class reference."""
        failures = []
        for idx, group in enumerate(self.size_classes):
            ref_fname = max(group, key=lambda f: self.tables[f].height)
            ref_df    = self.tables[ref_fname]
            if "labels" not in ref_df.columns or ref_df.height == 0:
                continue
            ref_prev = ref_df["labels"].mean()
            for fname in group:
                if fname == ref_fname:
                    continue
                df = self.tables[fname]
                if "labels" not in df.columns or df.height == 0:
                    continue
                prev  = df["labels"].mean()
                delta = abs(prev - ref_prev)
                if delta > PREVALENCE_TOLERANCE:
                    failures.append(
                        f"  [{self._class_label(idx, group)}] "
                        f"{fname}: prevalence={prev:.3f} "
                        f"(ref={ref_prev:.3f}, delta={delta:.3f})"
                    )
        if failures:
            self.fail(
                f"[{self.results_key}] prevalence inconsistency "
                f"(tol={PREVALENCE_TOLERANCE}):\n"
                + "\n".join(failures)
            )

    def test_print_consistency_summary(self):
        """Always passes; prints size classes, coverage%, and prevalence."""
        lines = [
            f"\n\n[{self.results_key}] Consistency summary"
            f" ({len(self.size_classes)} size class(es)):",
        ]
        for idx, group in enumerate(self.size_classes):
            ref_fname = max(group, key=lambda f: self.tables[f].height)
            ref_rows  = self.tables[ref_fname].height
            lines.append(
                f"\n  Size class {idx}  (reference: {ref_fname}, {ref_rows} rows)"
            )
            lines.append(
                f"  {'File':<60}  {'Rows':>6}  {'Cover%':>7}  {'Prev':>6}"
            )
            lines.append("  " + "-" * 82)
            for fname in sorted(group, key=lambda f: self.tables[f].height, reverse=True):
                df    = self.tables[fname]
                cover = 100.0 * df.height / ref_rows if ref_rows else 0
                prev  = (
                    f"{df['labels'].mean():.3f}"
                    if "labels" in df.columns and df.height
                    else "N/A"
                )
                marker = " ← ref" if fname == ref_fname else ""
                lines.append(
                    f"  {fname:<60}  {df.height:>6}  {cover:>6.1f}%  {prev:>6}{marker}"
                )
        print("\n".join(lines))


# ── Subject-ID integrity check ───────────────────────────────────────────────

def _load_meds_v1_test_ids(
    test_dir: str,
    cfg,
) -> tuple[set[int], set[int]]:
    """Read valid positive and negative subject IDs from MEDS 0.1.0 test shards.

    MEDS 0.1.0 shards store patient IDs inside a ``label`` struct field
    (``label.patient_id``), not as a top-level ``subject_id`` column.
    ``ValidPatientMEDSFilter`` is used to restrict to patients that are actually
    part of the cohort-control study — patients not in the cohort-control
    matching list are discarded.

    Returns:
        (pos_ids, neg_ids) — sets of integer subject IDs
    """
    from structured.filters import ValidPatientMEDSFilter

    vpf = ValidPatientMEDSFilter(cfg)

    parquet_files = sorted(
        f for f in os.listdir(test_dir) if f.endswith(".parquet")
    )

    pos_ids: set[int] = set()
    neg_ids: set[int] = set()

    for fname in tqdm(parquet_files, desc="loading MEDS 0.1.0 test split", unit="shard"):
        path = os.path.join(test_dir, fname)
        try:
            # MEDS 0.1.0: patient ID lives inside the ``label`` struct as
            # ``patient_id`` (renamed to subject_id by _flatten_meds_01_shard).
            df = polars.read_parquet(path, columns=["label"])
            label_df = df.select([
                polars.col("label").struct.field("patient_id").alias("subject_id"),
                polars.col("label").struct.field("boolean_value"),
            ])
            for pid, bool_val in label_df.iter_rows():
                if pid not in vpf.valid_patients:
                    continue
                # Cohort patients are DCM positives; controls are negatives.
                if pid in vpf.cohort_patients:
                    pos_ids.add(pid)
                elif pid in vpf.control_patients:
                    neg_ids.add(pid)
        except Exception:  # noqa: BLE001
            pass  # silently skip unreadable shards

    return pos_ids, neg_ids


class TestResultsSubjectIntegrity(_ResultsBase):
    """Every result ID must belong to the MEDS 0.1.0 test split; coverage is reported.

    Test-split subject IDs are loaded exclusively from the MEDS 0.1.0 legacy
    path (``meds_legacy/test/``).  ``ValidPatientMEDSFilter`` is used to
    distinguish DCM-positive (cohort) from negative (control) patients so that
    label assignment in result files can be verified against ground truth.
    The class is skipped if the legacy test directory does not exist.
    """

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()

        from conftest import options as _pytest_options

        sql_name = _pytest_options.get("sql", "bjc")
        cfg = _hydra_cfg(sql_name)

        meds_base = str(cfg.paths.meds_path)

        # Notes pipeline uses MEDS 0.1.0 only — no fallback to 0.4.0
        test_dir = os.path.join(
            meds_base.replace("meds", "meds_legacy"), "test"
        )
        if not os.path.isdir(test_dir):
            raise unittest.SkipTest(
                f"MEDS 0.1.0 test split not found at {test_dir}"
            )

        parquet_files = sorted(f for f in os.listdir(test_dir) if f.endswith(".parquet"))
        if not parquet_files:
            raise unittest.SkipTest(
                f"No parquet files found in MEDS 0.1.0 test dir: {test_dir}"
            )

        try:
            pos_ids, neg_ids = _load_meds_v1_test_ids(test_dir, cfg)
        except Exception as exc:  # noqa: BLE001
            raise unittest.SkipTest(
                f"Could not initialise ValidPatientMEDSFilter: {exc}"
            )

        test_ids = pos_ids | neg_ids
        if not test_ids:
            raise unittest.SkipTest(
                f"No valid subject IDs found in {test_dir}"
            )

        cls.pos_ids       = pos_ids
        cls.neg_ids       = neg_ids
        cls.test_ids      = test_ids
        cls.test_dir      = test_dir
        cls.meds_version  = "0.1.0"

    def test_result_ids_subset_of_test_split(self):
        """Every result subject ID must appear in the MEDS test split."""
        failures = []
        for fname, df in self.tables.items():
            if "id" not in df.columns:
                continue
            result_ids = set(df["id"].to_list())
            stray = result_ids - self.test_ids
            if stray:
                failures.append(
                    f"  {fname}: {len(stray)} ID(s) not in test split "
                    f"(e.g. {sorted(stray)[:5]})"
                )
        if failures:
            self.fail(
                f"[{self.results_key}] result IDs outside MEDS {self.meds_version} "
                f"test split ({len(self.test_ids)} subjects):\n"
                + "\n".join(failures)
            )

    def test_label_assignment_matches_ground_truth(self):
        """Result labels must agree with ground-truth cohort/control membership.

        Patients labeled 1 in a result file must be DCM cohort patients;
        patients labeled 0 must be controls.  Mismatches indicate a bug in
        label assignment or a shard contamination issue.
        """
        failures = []
        for fname, df in self.tables.items():
            if "id" not in df.columns or "labels" not in df.columns:
                continue
            wrong_pos = []  # labeled 1 but actually a control
            wrong_neg = []  # labeled 0 but actually a cohort patient
            for pid, lbl in df.select(["id", "labels"]).iter_rows():
                if lbl == 1 and pid in self.neg_ids and pid not in self.pos_ids:
                    wrong_pos.append(pid)
                elif lbl == 0 and pid in self.pos_ids and pid not in self.neg_ids:
                    wrong_neg.append(pid)
            if wrong_pos:
                failures.append(
                    f"  {fname}: {len(wrong_pos)} control(s) labeled positive "
                    f"(e.g. {sorted(wrong_pos)[:5]})"
                )
            if wrong_neg:
                failures.append(
                    f"  {fname}: {len(wrong_neg)} cohort patient(s) labeled negative "
                    f"(e.g. {sorted(wrong_neg)[:5]})"
                )
        if failures:
            self.fail(
                f"[{self.results_key}] label/ground-truth mismatches "
                f"({len(self.pos_ids)} pos, {len(self.neg_ids)} neg in test split):\n"
                + "\n".join(failures)
            )

    def test_print_subject_integrity_summary(self):
        """Always passes; prints per-file ID coverage vs the test split."""
        n_pos  = len(self.pos_ids)
        n_neg  = len(self.neg_ids)
        n_test = len(self.test_ids)
        lines = [
            f"\n\n[{self.results_key}] Subject-ID integrity summary "
            f"(MEDS {self.meds_version} test split: "
            f"{n_test} subjects, {n_pos} pos / {n_neg} neg):",
            f"  {'File':<60}  {'IDs':>6}  {'Cover%':>7}  {'Stray':>6}  {'BadLbl':>7}",
            "  " + "-" * 92,
        ]
        for fname in self.parquet_files:
            if fname not in self.tables:
                lines.append(f"  {fname:<60}  [LOAD ERROR]")
                continue
            df = self.tables[fname]
            if "id" not in df.columns:
                lines.append(f"  {fname:<60}  [no id col]")
                continue
            result_ids = set(df["id"].to_list())
            n_ids  = len(result_ids)
            cover  = 100.0 * n_ids / n_test if n_test else 0
            stray  = len(result_ids - self.test_ids)
            bad_lbl = 0
            if "labels" in df.columns:
                for pid, lbl in df.select(["id", "labels"]).iter_rows():
                    if lbl == 1 and pid in self.neg_ids and pid not in self.pos_ids:
                        bad_lbl += 1
                    elif lbl == 0 and pid in self.pos_ids and pid not in self.neg_ids:
                        bad_lbl += 1
            lines.append(
                f"  {fname:<60}  {n_ids:>6}  {cover:>6.1f}%  {stray:>6}  {bad_lbl:>7}"
            )
        print("\n".join(lines))


# ── OpenAI cache completeness check ─────────────────────────────────────────

class TestOpenAICacheCompleteness(unittest.TestCase):
    """Verify that the OpenAI embedding/completion cache covers the test split.

    For each ``.pkl`` file under ``config.paths.openai_cache``, the test loads
    the pickle, counts the keys (subject IDs), and compares against the test
    split subject count.  A cache below ``MIN_COVERAGE_FRACTION`` of the test
    split is flagged — this is the root cause of inflated prevalence when
    controls (negatives) are systematically absent from the cache.
    """

    @classmethod
    def setUpClass(cls) -> None:
        from conftest import options as _pytest_options

        sql_name = _pytest_options.get("sql", "bjc")
        cfg = _hydra_cfg(sql_name)

        cache_dir = str(cfg.paths.openai_cache)
        if not os.path.isdir(cache_dir):
            raise unittest.SkipTest(
                f"OpenAI cache directory not found: {cache_dir}"
            )

        pkl_files = sorted(f for f in os.listdir(cache_dir) if f.endswith(".pkl"))
        if not pkl_files:
            raise unittest.SkipTest(
                f"No .pkl cache files found in {cache_dir}"
            )

        # Load test split for reference count — MEDS 0.1.0 only (notes pipeline)
        meds_base = str(cfg.paths.meds_path)
        legacy_test = os.path.join(
            meds_base.replace("meds", "meds_legacy"), "test"
        )

        pos_ids: set[int] = set()
        neg_ids: set[int] = set()
        meds_version = "0.1.0"
        if os.path.isdir(legacy_test):
            try:
                pos_ids, neg_ids = _load_meds_v1_test_ids(legacy_test, cfg)
            except Exception:  # noqa: BLE001
                pass  # ValidPatientMEDSFilter unavailable — tests will skip/warn

        # Load each cache file
        caches: dict[str, dict] = {}
        load_errors: dict[str, str] = {}
        for fname in tqdm(pkl_files, desc="loading OpenAI caches", unit="file"):
            path = os.path.join(cache_dir, fname)
            try:
                with open(path, "rb") as fh:
                    obj = pickle.load(fh)
                caches[fname] = obj if isinstance(obj, dict) else {}
            except Exception as exc:  # noqa: BLE001
                load_errors[fname] = str(exc)

        cls.cache_dir    = cache_dir
        cls.pkl_files    = pkl_files
        cls.caches       = caches
        cls.load_errors  = load_errors
        cls.pos_ids      = pos_ids
        cls.neg_ids      = neg_ids
        cls.test_ids     = pos_ids | neg_ids
        cls.meds_version = meds_version

    def test_all_cache_files_loadable(self):
        """Every .pkl must be readable."""
        if self.load_errors:
            lines = [f"{len(self.load_errors)} cache file(s) failed to load:"]
            for fname, err in self.load_errors.items():
                lines.append(f"  {fname}: {err}")
            self.fail("\n".join(lines))

    def test_cache_coverage_vs_test_split(self):
        """Each cache must cover ≥ MIN_COVERAGE_FRACTION of both positives and negatives.

        A low-coverage cache indicates an interrupted or rate-limited run and
        will produce inflated positive prevalence in results that rely on it.
        Checked separately for positives and negatives so a cache that has all
        positives but few negatives (or vice versa) is flagged.
        """
        if not self.test_ids:
            self.skipTest("No test-split subject IDs available for comparison")

        failures = []
        for fname, cache in self.caches.items():
            for label, ids in [("positives", self.pos_ids), ("negatives", self.neg_ids)]:
                n_total = len(ids)
                if n_total == 0:
                    continue
                n_cached = sum(1 for pid in ids if pid in cache)
                min_n = math.ceil(n_total * MIN_COVERAGE_FRACTION)
                if n_cached < min_n:
                    pct = 100.0 * n_cached / n_total
                    failures.append(
                        f"  {fname} [{label}]: {n_cached}/{n_total} "
                        f"({pct:.1f}%; need ≥{min_n})"
                    )
        if failures:
            self.fail(
                f"{len(failures)} cache/class combination(s) below "
                f"{MIN_COVERAGE_FRACTION*100:.0f}% test-split coverage "
                f"(MEDS {self.meds_version}):\n"
                + "\n".join(failures)
            )

    def test_cache_ids_subset_of_test_split(self):
        """Cache keys should be a subset of test-split subject IDs.

        Keys from other splits would indicate a cache contaminated with
        train/val data.
        """
        if not self.test_ids:
            self.skipTest("No test-split subject IDs available for comparison")

        failures = []
        for fname, cache in self.caches.items():
            stray = set(cache.keys()) - self.test_ids
            if stray:
                failures.append(
                    f"  {fname}: {len(stray)} key(s) not in test split "
                    f"(e.g. {sorted(stray)[:5]})"
                )
        if failures:
            self.fail(
                f"{len(failures)} cache file(s) with keys outside the "
                f"MEDS {self.meds_version} test split:\n"
                + "\n".join(failures)
            )

    def test_print_cache_summary(self):
        """Always passes; prints per-cache entry count and pos/neg coverage."""
        n_pos  = len(self.pos_ids)
        n_neg  = len(self.neg_ids)
        n_test = len(self.test_ids)
        lines = [
            f"\n\nOpenAI cache summary ({len(self.caches)} file(s) in {self.cache_dir}):",
            f"  Test split: {n_test} subjects "
            f"({n_pos} pos / {n_neg} neg, MEDS {self.meds_version or 'unknown'})",
            f"  {'File':<60}  {'Entries':>8}  {'Cover%':>7}  "
            f"{'POS%':>6}  {'NEG%':>6}  {'Stray':>6}",
            "  " + "-" * 100,
        ]
        for fname in self.pkl_files:
            if fname in self.load_errors:
                lines.append(f"  {fname:<60}  [LOAD ERROR: {self.load_errors[fname][:40]}]")
                continue
            cache = self.caches.get(fname, {})
            n = len(cache)
            cover = 100.0 * n / n_test if n_test else 0
            stray = len(set(cache.keys()) - self.test_ids) if self.test_ids else 0
            pos_pct = (
                100.0 * sum(1 for pid in self.pos_ids if pid in cache) / n_pos
                if n_pos else 0.0
            )
            neg_pct = (
                100.0 * sum(1 for pid in self.neg_ids if pid in cache) / n_neg
                if n_neg else 0.0
            )
            lines.append(
                f"  {fname:<60}  {n:>8}  {cover:>6.1f}%  "
                f"{pos_pct:>5.1f}%  {neg_pct:>5.1f}%  {stray:>6}"
            )
        print("\n".join(lines))


# ── Statistical validity: AUROC + cross-model concordance ────────────────────

class TestResultsStatisticalValidity(_ResultsBase):
    """Statistical validity checks: AUROC discrimination and cross-model concordance.

    AUROC (Mann-Whitney U)
    ----------------------
    The Mann-Whitney U statistic equals AUROC × n_pos × n_neg, making
    mannwhitneyu() the exact non-parametric AUROC significance test.

    Three distinct outcomes are distinguished:

      ✓  AUROC significantly > 0.5  (p_greater < ALPHA)  — good discrimination
      ~  AUROC not significantly different from 0.5 in either direction
           — weak/random baseline; printed as a warning, not a failure.
           Zero-shot models often land here and that is expected.
      ✗  AUROC significantly < 0.5  (p_less < ALPHA)  — inverted predictions;
           hard failure indicating a label or output-sign bug.

    Cross-model concordance (Spearman ρ)
    -------------------------------------
    Within each size class, every pair of result files is rank-correlated on
    their shared patient IDs.  Anticorrelated pairs (ρ < MIN_RHO with
    p < CONCORDANCE_ALPHA) are a hard failure: model A ranking a patient
    highest-risk while model B ranks them lowest-risk means at least one model
    is systematically broken.  Weak-positive or near-zero correlation between
    models using different modalities (e.g. EHR vs notes) is expected and
    not flagged.

    Skipped when scipy is not installed.
    """

    ALPHA: float = 0.05
    MIN_CLASS_SIZE: int = 5
    MIN_SHARED_PATIENTS: int = 30
    MIN_RHO: float = -0.20
    CONCORDANCE_ALPHA: float = 0.05

    @classmethod
    def setUpClass(cls) -> None:
        if not _SCIPY_AVAILABLE:
            raise unittest.SkipTest("scipy not installed — skipping statistical validity tests")
        super().setUpClass()
        cls.size_classes = _size_classes(cls.tables)

    # ── AUROC helpers ─────────────────────────────────────────────────────────

    def _auroc_stats(self, df: polars.DataFrame):
        """Return (auroc, p_greater, p_less, n_pos, n_neg) or None."""
        pair = _logit_family(df)
        if pair is None or "labels" not in df.columns:
            return None
        _, pos_col = pair
        pos_scores = df.filter(polars.col("labels") == 1)[pos_col].drop_nulls().to_list()
        neg_scores = df.filter(polars.col("labels") == 0)[pos_col].drop_nulls().to_list()
        if len(pos_scores) < self.MIN_CLASS_SIZE or len(neg_scores) < self.MIN_CLASS_SIZE:
            return None
        stat_g, p_greater = _mannwhitneyu(pos_scores, neg_scores, alternative="greater")
        _,      p_less    = _mannwhitneyu(pos_scores, neg_scores, alternative="less")
        auroc = stat_g / (len(pos_scores) * len(neg_scores))
        return auroc, p_greater, p_less, len(pos_scores), len(neg_scores)

    # ── concordance helpers ───────────────────────────────────────────────────

    def _score_map(self, df: polars.DataFrame) -> dict[int, float] | None:
        """Return {subject_id: pos_logit} or None."""
        pair = _logit_family(df)
        if pair is None or "id" not in df.columns:
            return None
        _, pos_col = pair
        return {
            int(pid): float(score)
            for pid, score in df.select(["id", pos_col]).drop_nulls().iter_rows()
        }

    def _pairwise(self) -> list[tuple]:
        """Return (fname_a, fname_b, rho, p, n_shared) for all within-class pairs."""
        results = []
        for group in self.size_classes:
            maps = {
                f: self._score_map(self.tables[f])
                for f in group
                if f in self.tables
            }
            maps = {f: s for f, s in maps.items() if s is not None}
            fnames = sorted(maps)
            for i, fa in enumerate(fnames):
                for fb in fnames[i + 1:]:
                    shared = sorted(set(maps[fa]) & set(maps[fb]))
                    if len(shared) < self.MIN_SHARED_PATIENTS:
                        continue
                    a = [maps[fa][pid] for pid in shared]
                    b = [maps[fb][pid] for pid in shared]
                    rho, p = _spearmanr(a, b)
                    results.append((fa, fb, float(rho), float(p), len(shared)))
        return results

    # ── tests ─────────────────────────────────────────────────────────────────

    def test_auroc_not_inverted(self):
        """Hard failure: AUROC significantly < 0.5 indicates inverted predictions.

        This catches label-sign bugs (labels accidentally flipped) or output-sign
        bugs (logit_0 and logit_1 swapped).  A weak zero-shot model with AUROC
        near 0.5 is not flagged here — see test_print_statistical_summary for
        the full breakdown including weak models.
        """
        failures = []
        for fname, df in self.tables.items():
            stats = self._auroc_stats(df)
            if stats is None:
                continue
            auroc, _, p_less, n_pos, n_neg = stats
            if p_less < self.ALPHA:
                failures.append(
                    f"  {fname}: AUROC={auroc:.3f}  p_less={p_less:.4g}"
                    f"  (n_pos={n_pos}, n_neg={n_neg})"
                )
        if failures:
            self.fail(
                f"[{self.results_key}] {len(failures)} file(s) with AUROC "
                f"significantly < 0.5 — likely a label or output-sign bug "
                f"(alpha={self.ALPHA}):\n" + "\n".join(failures)
            )

    def test_no_anticorrelated_pairs(self):
        """Hard failure: no within-class model pair should be significantly anticorrelated."""
        failures = []
        for fa, fb, rho, p, n in self._pairwise():
            if rho < self.MIN_RHO and p < self.CONCORDANCE_ALPHA:
                failures.append(
                    f"  {fa}\n"
                    f"    vs {fb}\n"
                    f"    ρ={rho:.3f}  p={p:.4g}  n_shared={n}"
                )
        if failures:
            self.fail(
                f"[{self.results_key}] {len(failures)} anticorrelated pair(s) "
                f"(ρ < {self.MIN_RHO}, p < {self.CONCORDANCE_ALPHA}):\n"
                + "\n".join(failures)
            )

    def test_print_statistical_summary(self):
        """Always passes; prints AUROC discrimination and concordance matrix."""
        alpha = self.ALPHA

        # ── AUROC table ───────────────────────────────────────────────────────
        lines = [
            f"\n\n[{self.results_key}] AUROC discrimination summary (alpha={alpha}):",
            f"  {'File':<60}  {'AUROC':>6}  {'p>0.5':>8}  {'p<0.5':>8}  {'status':>8}",
            "  " + "-" * 98,
        ]
        for fname in self.parquet_files:
            if fname not in self.tables:
                lines.append(f"  {fname:<60}  [LOAD ERROR]")
                continue
            stats = self._auroc_stats(self.tables[fname])
            if stats is None:
                lines.append(f"  {fname:<60}  [skip]")
                continue
            auroc, p_greater, p_less, n_pos, n_neg = stats
            if p_less < alpha:
                status = "INVERTED"
            elif p_greater < alpha:
                status = "✓ good"
            else:
                status = "~ weak"
            lines.append(
                f"  {fname:<60}  {auroc:>6.3f}  {p_greater:>8.4g}  {p_less:>8.4g}  {status:>8}"
            )

        # ── concordance matrix ────────────────────────────────────────────────
        lines.append(f"\n[{self.results_key}] Cross-model Spearman ρ (within size class):")
        for idx, group in enumerate(self.size_classes):
            maps = {
                f: self._score_map(self.tables[f])
                for f in group
                if f in self.tables
            }
            maps = {f: s for f, s in maps.items() if s is not None}
            fnames = sorted(maps)
            if len(fnames) < 2:
                continue
            labels = [f[-44:] for f in fnames]
            lines.append(f"\n  Size class {idx}  ({len(fnames)} files):")
            lines.append("  " + " " * 46 + "  ".join(f"{lb:>7}" for lb in labels))
            lines.append("  " + "-" * (46 + 9 * len(fnames)))
            for fa, la in zip(fnames, labels):
                row = [f"  {la:<46}"]
                for fb in fnames:
                    if fa == fb:
                        row.append(f"{'1.000':>7}")
                        continue
                    shared = sorted(set(maps[fa]) & set(maps.get(fb, {})))
                    if len(shared) < self.MIN_SHARED_PATIENTS:
                        row.append(f"{'  n/a':>7}")
                        continue
                    rho, _ = _spearmanr(
                        [maps[fa][p] for p in shared],
                        [maps[fb][p] for p in shared],
                    )
                    row.append(f"{rho:>7.3f}")
                lines.append("  ".join(row))

        print("\n".join(lines))


if __name__ == "__main__":
    unittest.main()
