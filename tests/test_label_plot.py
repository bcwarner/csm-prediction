"""Test that label_condensed.pq loads correctly and produces a class-distribution plot.

Reads the real file from ``paths.characteristics`` (resolved via Hydra config).
The plot is written to the same directory so it shows up in PyCharm next to the
source data.

Skipped automatically if the characteristics directory or the file itself is absent.

Run with:
    pytest tests/test_label_plot.py -v
    pytest tests/test_label_plot.py -v --sql=merative
"""

from __future__ import annotations

import os
import unittest

import matplotlib
matplotlib.use("Agg")  # headless – no display required

import matplotlib.pyplot as plt
import polars


def _hydra_cfg(sql_name: str):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    conf_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "conf"))
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=conf_dir, version_base="1.1"):
        cfg = compose(config_name="config", overrides=[f"sql={sql_name}"])
    GlobalHydra.instance().clear()
    return cfg


class TestLabelCondensedPlot(unittest.TestCase):
    """Load label_condensed.pq from the patient characteristics directory and
    verify its contents + produce a visible class-distribution plot."""

    @classmethod
    def setUpClass(cls):
        from conftest import options as _pytest_options
        sql_name = _pytest_options.get("sql", "bjc")
        cfg = _hydra_cfg(sql_name)

        cls.characteristics_dir = cfg.paths.characteristics
        cls.pid_col = cfg.sql.export.patient_id
        cls.pq_path = os.path.join(cls.characteristics_dir, "label_condensed.pq")

        if not os.path.isdir(cls.characteristics_dir):
            raise unittest.SkipTest(
                f"Characteristics directory not found: {cls.characteristics_dir}"
            )
        if not os.path.isfile(cls.pq_path):
            raise unittest.SkipTest(
                f"label_condensed.pq not found at {cls.pq_path}; "
                "run compute_tokens.py first"
            )

        cls.df = polars.read_parquet(cls.pq_path)

        # Normalise column name: accept subject_id as an alias for person_id
        if cls.pid_col not in cls.df.columns and "subject_id" in cls.df.columns:
            cls.df = cls.df.rename({"subject_id": cls.pid_col})

        n_pos = cls.df.filter(polars.col("label") == 1).height
        n_neg = cls.df.filter(polars.col("label") == 0).height
        total = len(cls.df)
        print(
            f"\nlabel_condensed.pq ({sql_name}):\n"
            f"  DCM+  (label=1): {n_pos:>6,}  ({n_pos / total:.1%})\n"
            f"  DCM-  (label=0): {n_neg:>6,}  ({n_neg / total:.1%})\n"
            f"  Total           : {total:>6,}"
        )

    # ------------------------------------------------------------------
    # Schema / data-integrity checks
    # ------------------------------------------------------------------

    def test_required_columns(self):
        """DataFrame must expose person_id and label columns."""
        self.assertIn(self.pid_col, self.df.columns)
        self.assertIn("label", self.df.columns)

    def test_label_values_binary(self):
        """label column must contain only 0 and 1."""
        unique = set(self.df["label"].unique().to_list())
        self.assertTrue(
            unique.issubset({0, 1}),
            f"Unexpected label values: {unique}",
        )

    def test_non_empty(self):
        """Dataset must have at least one row."""
        self.assertGreater(len(self.df), 0)

    def test_both_classes_present(self):
        """Both DCM+ and DCM− patients must exist."""
        labels_present = set(self.df["label"].unique().to_list())
        self.assertIn(0, labels_present, "No DCM− (label=0) patients found")
        self.assertIn(1, labels_present, "No DCM+ (label=1) patients found")

    def test_unique_person_ids(self):
        """Each person_id should appear exactly once (no duplicate rows)."""
        n_unique = self.df[self.pid_col].n_unique()
        self.assertEqual(
            n_unique,
            len(self.df),
            f"Duplicate {self.pid_col} values detected: "
            f"{len(self.df)} rows but {n_unique} unique IDs",
        )

    # ------------------------------------------------------------------
    # Prevalence
    # ------------------------------------------------------------------

    def test_prevalence_value(self):
        """Prevalence (DCM+ fraction) must be a finite float in (0, 1)."""
        n_pos = self.df.filter(polars.col("label") == 1).height
        prevalence = n_pos / len(self.df)
        self.assertGreater(prevalence, 0.0)
        self.assertLess(prevalence, 1.0)

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------

    def test_class_distribution_plot(self):
        """Bar chart of DCM+/DCM− counts is written to the characteristics directory."""
        counts = (
            self.df.group_by("label")
            .agg(polars.len().alias("n"))
            .sort("label")
        )
        label_names = {0: "DCM−", 1: "DCM+"}
        x_labels = [label_names[v] for v in counts["label"].to_list()]
        y_values = counts["n"].to_list()
        total = sum(y_values)

        fig, ax = plt.subplots(figsize=(4, 3))
        bars = ax.bar(x_labels, y_values, color=["#4C72B0", "#DD8452"])
        for bar, val in zip(bars, y_values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + total * 0.01,
                f"{val:,}\n({val / total:.1%})",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_ylabel("Patients")
        ax.set_title("Class Distribution (label_condensed.pq)")
        ax.set_ylim(0, max(y_values) * 1.2)
        plt.tight_layout()

        out_path = os.path.join(self.characteristics_dir, "label_distribution.png")
        plt.savefig(out_path, dpi=150)
        plt.close(fig)

        self.assertTrue(os.path.exists(out_path), "Plot file was not created")
        self.assertGreater(os.path.getsize(out_path), 0, "Plot file is empty")
        print(f"\nPlot saved to: {out_path}")


if __name__ == "__main__":
    unittest.main()
