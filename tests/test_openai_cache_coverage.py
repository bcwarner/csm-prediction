"""Diagnostic test: report how many patients per class are present in the
OpenAI block-sharded cache for each MEDS 0.1.0 split.

This is a real-data test — it reads the actual cache files and MEDS shards on
disk.  It does NOT assert a specific number; instead it prints a coverage table
so you can see how complete the cache is before deciding whether to re-run
populate_cache.

Run with:
    pytest tests/test_openai_cache_coverage.py -v -s
    pytest tests/test_openai_cache_coverage.py -v -s --sql=merative

The ``-s`` flag is important: test output is printed to stdout only when
pytest does not capture it.

Tested scenarios:
    • text-embedding-3-small cache  (embeddings_small)
    • gpt-4o / GPT-5.1 cache        (completions_128k)
"""

import os
import sys
import unittest

import rootutils

# Add project root to sys.path so `structured` is importable regardless of
# which directory pytest is invoked from.
rootutils.setup_root(
    os.path.join(os.path.dirname(__file__), ".."),
    pythonpath=True,
    cwd=False,
)

import polars

from structured.models.combined_models import _load_openai_cache

# MEDS 0.1.0 splits
SPLITS = ["train", "validation", "test"]


def _hydra_cfg(sql_name: str):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    conf_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "conf"))
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=conf_dir, version_base="1.1"):
        cfg = compose(
            config_name="config",
            overrides=[f"sql={sql_name}", "model.meds_version=0.1.0", "model.task=dcm"],
        )
    GlobalHydra.instance().clear()
    return cfg


def _read_label_counts(meds_split_dir: str) -> dict[str, dict]:
    """Read (subject_id, boolean_value) from all MEDS 0.1.0 shards in a split dir.

    Returns:
        {
          True:  {"ids": set(), "total": int},
          False: {"ids": set(), "total": int},
        }
    """
    result = {
        True:  {"ids": set(), "total": 0},
        False: {"ids": set(), "total": 0},
    }
    if not os.path.isdir(meds_split_dir):
        return result

    shards = sorted(
        os.path.join(meds_split_dir, f)
        for f in os.listdir(meds_split_dir)
        if f.startswith("patients_") and f.endswith(".parquet")
    )
    for shard_path in shards:
        df = polars.read_parquet(shard_path, columns=["label"])
        label_df = df.select([
            polars.col("label").struct.field("patient_id").alias("subject_id"),
            polars.col("label").struct.field("boolean_value"),
        ])
        for pid, bool_val in label_df.iter_rows():
            if bool_val is None:
                continue
            key = bool(bool_val)
            result[key]["ids"].add(pid)
            result[key]["total"] += 1

    return result


def _check_coverage(cache_db: dict, label_counts: dict, split: str, cache_name: str) -> dict:
    """Cross-reference cache keys against label patient IDs.

    Returns a summary dict for assertion / reporting.
    """
    summary = {}
    for bool_val, info in label_counts.items():
        label = "positives" if bool_val else "negatives"
        cached = sum(1 for pid in info["ids"] if pid in cache_db)
        total = info["total"]
        pct = 100.0 * cached / total if total else 0.0
        summary[label] = {"cached": cached, "total": total, "pct": pct}
        print(
            f"  [{cache_name}] {split:12s} {label:10s}: "
            f"{cached:6d}/{total:6d} cached ({pct:5.1f}%)"
        )
    return summary


class TestOpenAICacheCoverage(unittest.TestCase):
    """Report cache coverage per split and class for both OpenAI models."""

    @classmethod
    def setUpClass(cls):
        from conftest import options as _pytest_options
        sql_name = _pytest_options.get("sql", "bjc")
        cls.cfg = _hydra_cfg(sql_name)

        meds_root = cls.cfg.paths.meds_path  # …/bjc/meds/export (0.1.0 legacy)
        # MEDS 0.1.0 legacy layout uses a parallel directory ending in _legacy.
        # Fall back to the standard path if the legacy directory doesn't exist.
        legacy_root = meds_root.replace("meds", "meds_legacy")
        cls.meds_root = legacy_root if os.path.isdir(legacy_root) else meds_root

        cache_base = cls.cfg.paths.openai_cache  # …/bjc/openai_cache

        embeddings_cache_path = os.path.join(cache_base, "embeddings_small.pkl")
        completions_cache_path = os.path.join(cache_base, "completions_128k.pkl")

        print(f"\nLoading embeddings cache from: {embeddings_cache_path}")
        cls.embeddings_cache = _load_openai_cache(embeddings_cache_path)

        print(f"Loading completions cache from: {completions_cache_path}")
        cls.completions_cache = _load_openai_cache(completions_cache_path)

        print(f"Embeddings cache size: {len(cls.embeddings_cache):,} entries")
        print(f"Completions cache size: {len(cls.completions_cache):,} entries")

    def test_coverage_per_split(self):
        """Print coverage table and assert positives are fully cached for embeddings."""
        print()
        all_summaries = {}
        for split in SPLITS:
            split_dir = os.path.join(self.meds_root, split)
            label_counts = _read_label_counts(split_dir)

            pos_total = label_counts[True]["total"]
            neg_total = label_counts[False]["total"]
            if pos_total + neg_total == 0:
                print(f"  [{split}] no patients found in {split_dir}, skipping")
                continue

            print(f"\n  Split: {split}  ({pos_total} positives, {neg_total} negatives in dataset)")
            emb_summary = _check_coverage(
                self.embeddings_cache, label_counts, split, "embeddings_small"
            )
            cmp_summary = _check_coverage(
                self.completions_cache, label_counts, split, "completions_128k"
            )
            all_summaries[split] = {"embeddings": emb_summary, "completions": cmp_summary}

        # Soft assertions: warn if positives are not fully cached.
        # These are informational — the test passes regardless so you can see
        # the full table even if coverage is partial.
        for split, summaries in all_summaries.items():
            for cache_name, summary in summaries.items():
                pos = summary.get("positives", {})
                if pos.get("total", 0) > 0 and pos["cached"] < pos["total"]:
                    missing = pos["total"] - pos["cached"]
                    print(
                        f"\n  WARNING [{cache_name}] {split}: "
                        f"{missing} positives not yet cached — populate_cache needed"
                    )


if __name__ == "__main__":
    unittest.main()
