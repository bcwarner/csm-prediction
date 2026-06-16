"""Unit tests for the OpenAI block-sharded cache in combined_models.py.

The cache stores ``{patient_id: value}`` entries in a fixed number of block
files (``block_NNNN.pkl``), each holding the entries for patients whose
``patient_id % n_blocks`` maps to that block.  Writes are atomic via
write-to-temp-then-os.replace(), which is safe over SMB2+.

All tests use temporary directories and plain Python — no GPU, no API
credentials, no Lightning module instantiation required.

Tested functions:
    _cache_dir_from_path      — derive cache directory from config path
    _cache_block_path         — derive block file path for a patient
    _write_openai_cache_entry — atomic single-entry block read-modify-write
    _flush_openai_cache       — batch flush of full in-memory cache to blocks
    _load_openai_cache        — full cache load + legacy migration

Run with:
    pytest tests/test_openai_cache.py -v
"""

import os
import pickle
import tempfile
import unittest

from structured.models.combined_models import (
    _cache_dir_from_path,
    _cache_block_path,
    _flush_openai_cache,
    _load_openai_cache,
    _write_openai_cache_entry,
)

# Small block count used throughout tests so block assignments are predictable.
# patient 0 → block 0, patient 1 → block 1, patient 4 → block 0, etc.
N = 4


# ── _cache_dir_from_path ─────────────────────────────────────────────────────

class TestCacheDirFromPath(unittest.TestCase):

    def test_pkl_extension_stripped(self):
        self.assertEqual(
            _cache_dir_from_path("/data/openai/cache.pkl"),
            "/data/openai/cache",
        )

    def test_non_pkl_path_unchanged(self):
        self.assertEqual(
            _cache_dir_from_path("/data/openai/cache"),
            "/data/openai/cache",
        )

    def test_only_trailing_pkl_stripped(self):
        """Only the final .pkl is stripped, not one embedded in the stem."""
        self.assertEqual(
            _cache_dir_from_path("/data/pkl_stuff/cache.pkl"),
            "/data/pkl_stuff/cache",
        )


# ── _cache_block_path ────────────────────────────────────────────────────────

class TestCacheBlockPath(unittest.TestCase):

    def test_returns_path_inside_cache_dir(self):
        p = _cache_block_path("/cache", patient_id=0, n_blocks=N)
        self.assertTrue(p.startswith("/cache/"))

    def test_filename_is_block_pkl(self):
        p = _cache_block_path("/cache", patient_id=0, n_blocks=N)
        fname = os.path.basename(p)
        self.assertTrue(fname.startswith("block_") and fname.endswith(".pkl"))

    def test_modulo_assignment(self):
        """patient_id % n_blocks determines the block index."""
        p0 = _cache_block_path("/c", patient_id=0,  n_blocks=N)
        p4 = _cache_block_path("/c", patient_id=4,  n_blocks=N)
        p8 = _cache_block_path("/c", patient_id=8,  n_blocks=N)
        self.assertEqual(p0, p4)
        self.assertEqual(p0, p8)

    def test_different_blocks_for_different_remainders(self):
        p0 = _cache_block_path("/c", patient_id=0, n_blocks=N)
        p1 = _cache_block_path("/c", patient_id=1, n_blocks=N)
        self.assertNotEqual(p0, p1)

    def test_zero_padded_filename(self):
        """Block index is zero-padded to 4 digits."""
        p = _cache_block_path("/c", patient_id=0, n_blocks=N)
        self.assertIn("block_0000", os.path.basename(p))


# ── _write_openai_cache_entry ────────────────────────────────────────────────

class TestWriteOpenAICacheEntry(unittest.TestCase):

    def test_block_file_created(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            _write_openai_cache_entry(cache_dir, 0, "v", n_blocks=N)
            expected = os.path.basename(_cache_block_path(cache_dir, 0, N))
            self.assertIn(expected, os.listdir(cache_dir))

    def test_value_readable_from_block(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            _write_openai_cache_entry(cache_dir, 3, [1.0, 2.0], n_blocks=N)
            block_path = _cache_block_path(cache_dir, 3, N)
            with open(block_path, "rb") as fh:
                block = pickle.load(fh)
            self.assertEqual(block[3], [1.0, 2.0])

    def test_no_tmp_file_left_after_write(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            _write_openai_cache_entry(cache_dir, 0, "data", n_blocks=N)
            tmp_files = [f for f in os.listdir(cache_dir) if f.endswith(".tmp")]
            self.assertEqual(tmp_files, [])

    def test_two_patients_same_block_coexist(self):
        """Two patients that map to the same block are both stored in it."""
        with tempfile.TemporaryDirectory() as cache_dir:
            # patient 0 and patient N share block 0
            _write_openai_cache_entry(cache_dir, 0, "first",  n_blocks=N)
            _write_openai_cache_entry(cache_dir, N, "second", n_blocks=N)
            block_path = _cache_block_path(cache_dir, 0, N)
            with open(block_path, "rb") as fh:
                block = pickle.load(fh)
            self.assertEqual(block[0], "first")
            self.assertEqual(block[N], "second")

    def test_two_patients_different_blocks_get_separate_files(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            _write_openai_cache_entry(cache_dir, 0, "a", n_blocks=N)
            _write_openai_cache_entry(cache_dir, 1, "b", n_blocks=N)
            block_files = [f for f in os.listdir(cache_dir)
                           if f.startswith("block_") and f.endswith(".pkl")]
            self.assertEqual(len(block_files), 2)

    def test_overwrite_updates_value_preserves_others(self):
        """Re-writing one patient updates only that entry; block-mates are safe."""
        with tempfile.TemporaryDirectory() as cache_dir:
            _write_openai_cache_entry(cache_dir, 0, "old",       n_blocks=N)
            _write_openai_cache_entry(cache_dir, N, "neighbour", n_blocks=N)
            _write_openai_cache_entry(cache_dir, 0, "new",       n_blocks=N)
            block_path = _cache_block_path(cache_dir, 0, N)
            with open(block_path, "rb") as fh:
                block = pickle.load(fh)
            self.assertEqual(block[0], "new")
            self.assertEqual(block[N], "neighbour")

    def test_at_most_n_block_files(self):
        """Writing more than n_blocks distinct patients never exceeds n_blocks files."""
        with tempfile.TemporaryDirectory() as cache_dir:
            for pid in range(N * 3):  # 3× as many patients as blocks
                _write_openai_cache_entry(cache_dir, pid, pid, n_blocks=N)
            block_files = [f for f in os.listdir(cache_dir)
                           if f.startswith("block_") and f.endswith(".pkl")]
            self.assertLessEqual(len(block_files), N)

    def test_embedding_list_survives_round_trip(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            embedding = [float(i) / 1000 for i in range(1536)]
            _write_openai_cache_entry(cache_dir, 7, embedding, n_blocks=N)
            reloaded = _load_openai_cache(cache_dir, n_blocks=N)
            self.assertEqual(reloaded[7], embedding)


# ── Crash / SMB disconnect safety ───────────────────────────────────────────

class TestCacheAtomicSafety(unittest.TestCase):

    def test_completed_entries_survive_simulated_crash(self):
        """Entries written before a crash are readable on reload."""
        with tempfile.TemporaryDirectory() as cache_dir:
            _write_openai_cache_entry(cache_dir, 0, "safe", n_blocks=N)
            # Simulate crash — no cleanup runs
            reloaded = _load_openai_cache(cache_dir, n_blocks=N)
            self.assertEqual(reloaded[0], "safe")

    def test_orphaned_tmp_file_not_loaded(self):
        """A .tmp left by a crash is not mistaken for a valid block."""
        with tempfile.TemporaryDirectory() as cache_dir:
            _write_openai_cache_entry(cache_dir, 0, "good", n_blocks=N)
            # Simulate a crash between write and rename
            block_path = _cache_block_path(cache_dir, 1, N)
            tmp_path   = block_path + ".tmp"
            with open(tmp_path, "wb") as fh:
                pickle.dump({1: "partial"}, fh)
            reloaded = _load_openai_cache(cache_dir, n_blocks=N)
            self.assertIn(0, reloaded)
            self.assertNotIn(1, reloaded)

    def test_block_mates_safe_when_one_entry_crashes(self):
        """An in-progress write for patient A does not corrupt patient B's entry."""
        with tempfile.TemporaryDirectory() as cache_dir:
            # Both patients share block 0
            _write_openai_cache_entry(cache_dir, 0, "old_a", n_blocks=N)
            _write_openai_cache_entry(cache_dir, N, "b",     n_blocks=N)
            # Simulate crash: .tmp for block 0 written but not renamed
            block_path = _cache_block_path(cache_dir, 0, N)
            tmp_path   = block_path + ".tmp"
            with open(tmp_path, "wb") as fh:
                pickle.dump({0: "new_a", N: "b"}, fh)
            # Reload — tmp ignored, block file has the pre-crash state
            reloaded = _load_openai_cache(cache_dir, n_blocks=N)
            self.assertEqual(reloaded[0], "old_a")
            self.assertEqual(reloaded[N], "b")

    def test_corrupted_block_skipped_others_load(self):
        """A corrupted block file is skipped; entries in other blocks still load."""
        with tempfile.TemporaryDirectory() as cache_dir:
            _write_openai_cache_entry(cache_dir, 0, "good", n_blocks=N)
            bad_path = _cache_block_path(cache_dir, 1, N)
            with open(bad_path, "wb") as fh:
                fh.write(b"\x00corrupt")
            reloaded = _load_openai_cache(cache_dir, n_blocks=N)
            self.assertIn(0, reloaded)
            self.assertNotIn(1, reloaded)


# ── _load_openai_cache ───────────────────────────────────────────────────────

class TestLoadOpenAICache(unittest.TestCase):

    def test_empty_dir_returns_empty_dict(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            self.assertEqual(_load_openai_cache(cache_dir, n_blocks=N), {})

    def test_nonexistent_dir_created_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = os.path.join(tmp, "new_cache")
            result = _load_openai_cache(cache_dir, n_blocks=N)
            self.assertEqual(result, {})
            self.assertTrue(os.path.isdir(cache_dir))

    def test_all_entries_recovered(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            entries = {0: "a", 1: "b", 2: "c", 3: [1.0]}
            for sid, val in entries.items():
                _write_openai_cache_entry(cache_dir, sid, val, n_blocks=N)
            self.assertEqual(_load_openai_cache(cache_dir, n_blocks=N), entries)

    def test_patient_ids_are_integers(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            _write_openai_cache_entry(cache_dir, 123, "v", n_blocks=N)
            reloaded = _load_openai_cache(cache_dir, n_blocks=N)
            self.assertIn(123, reloaded)
            self.assertNotIn("123", reloaded)

    def test_accepts_pkl_suffixed_config_path(self):
        """Passing a .pkl-suffixed path (as stored in config) works correctly."""
        with tempfile.TemporaryDirectory() as tmp:
            cache_db_path = os.path.join(tmp, "cache.pkl")
            cache_dir = _cache_dir_from_path(cache_db_path)
            os.makedirs(cache_dir, exist_ok=True)
            _write_openai_cache_entry(cache_dir, 7, "hello", n_blocks=N)
            reloaded = _load_openai_cache(cache_db_path, n_blocks=N)
            self.assertEqual(reloaded[7], "hello")


# ── Legacy monolithic .pkl migration ────────────────────────────────────────

class TestMonolithicMigration(unittest.TestCase):

    def _write_mono(self, path: str, data: dict) -> None:
        with open(path, "wb") as fh:
            pickle.dump(data, fh)

    def test_all_entries_recovered_after_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_db = os.path.join(tmp, "cache.pkl")
            original = {0: "a", 1: "b", 2: "c", 3: "d"}
            self._write_mono(cache_db, original)
            reloaded = _load_openai_cache(cache_db, n_blocks=N)
            self.assertEqual(reloaded, original)

    def test_migrated_into_block_files(self):
        """Entries land in block_NNNN.pkl files, not in the old file."""
        with tempfile.TemporaryDirectory() as tmp:
            cache_db = os.path.join(tmp, "cache.pkl")
            self._write_mono(cache_db, {0: "x", N: "y"})
            _load_openai_cache(cache_db, n_blocks=N)
            cache_dir = _cache_dir_from_path(cache_db)
            block_files = [f for f in os.listdir(cache_dir)
                           if f.startswith("block_") and f.endswith(".pkl")]
            # patients 0 and N share block 0 → exactly one block file
            self.assertEqual(len(block_files), 1)

    def test_monolithic_renamed_not_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_db = os.path.join(tmp, "cache.pkl")
            self._write_mono(cache_db, {1: "v"})
            _load_openai_cache(cache_db, n_blocks=N)
            self.assertFalse(os.path.isfile(cache_db))
            self.assertTrue(os.path.isfile(cache_db + ".migrated"))

    def test_second_load_does_not_re_migrate(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_db = os.path.join(tmp, "cache.pkl")
            self._write_mono(cache_db, {5: "five"})
            _load_openai_cache(cache_db, n_blocks=N)   # first → migrates
            reloaded = _load_openai_cache(cache_db, n_blocks=N)  # second → reads blocks
            self.assertEqual(reloaded[5], "five")

    def test_new_entries_after_migration_coexist(self):
        """Entries written after migration merge with migrated entries on reload."""
        with tempfile.TemporaryDirectory() as tmp:
            cache_db = os.path.join(tmp, "cache.pkl")
            self._write_mono(cache_db, {0: "old"})
            _load_openai_cache(cache_db, n_blocks=N)
            cache_dir = _cache_dir_from_path(cache_db)
            _write_openai_cache_entry(cache_dir, 1, "new", n_blocks=N)
            reloaded = _load_openai_cache(cache_db, n_blocks=N)
            self.assertEqual(reloaded[0], "old")
            self.assertEqual(reloaded[1], "new")

    def test_block_count_bounded_after_migration(self):
        """Migration of 3×n_blocks patients produces at most n_blocks files."""
        with tempfile.TemporaryDirectory() as tmp:
            cache_db = os.path.join(tmp, "cache.pkl")
            self._write_mono(cache_db, {i: i for i in range(N * 3)})
            _load_openai_cache(cache_db, n_blocks=N)
            cache_dir = _cache_dir_from_path(cache_db)
            block_files = [f for f in os.listdir(cache_dir)
                           if f.startswith("block_") and f.endswith(".pkl")]
            self.assertLessEqual(len(block_files), N)


# ── _flush_openai_cache ──────────────────────────────────────────────────────

class TestFlushOpenAICache(unittest.TestCase):
    """Batch flush: all in-memory entries written, each block touched once."""

    def test_all_entries_on_disk_after_flush(self):
        """Every entry in cache_db appears in the block files after flush."""
        with tempfile.TemporaryDirectory() as cache_dir:
            cache_db = {0: "a", 1: "b", 2: "c", 3: "d"}
            _flush_openai_cache(cache_dir, cache_db, n_blocks=N)
            reloaded = _load_openai_cache(cache_dir, n_blocks=N)
            self.assertEqual(reloaded, cache_db)

    def test_at_most_n_block_files_written(self):
        """Flush never creates more than n_blocks files."""
        with tempfile.TemporaryDirectory() as cache_dir:
            cache_db = {i: i for i in range(N * 5)}
            _flush_openai_cache(cache_dir, cache_db, n_blocks=N)
            block_files = [f for f in os.listdir(cache_dir)
                           if f.startswith("block_") and f.endswith(".pkl")]
            self.assertLessEqual(len(block_files), N)

    def test_none_key_skipped(self):
        """A None key in cache_db does not produce a block file or crash."""
        with tempfile.TemporaryDirectory() as cache_dir:
            cache_db = {None: "should_be_skipped", 1: "real"}
            _flush_openai_cache(cache_dir, cache_db, n_blocks=N)
            reloaded = _load_openai_cache(cache_dir, n_blocks=N)
            self.assertIn(1, reloaded)
            self.assertNotIn(None, reloaded)

    def test_flush_overwrites_stale_block_entries(self):
        """A second flush with updated values replaces the old ones on disk."""
        with tempfile.TemporaryDirectory() as cache_dir:
            _flush_openai_cache(cache_dir, {0: "old"}, n_blocks=N)
            _flush_openai_cache(cache_dir, {0: "new"}, n_blocks=N)
            reloaded = _load_openai_cache(cache_dir, n_blocks=N)
            self.assertEqual(reloaded[0], "new")

    def test_flush_then_load_round_trip(self):
        """Flush followed by load recovers the exact same dict."""
        with tempfile.TemporaryDirectory() as cache_dir:
            original = {i: [float(i)] * 4 for i in range(N * 3)}
            _flush_openai_cache(cache_dir, original, n_blocks=N)
            self.assertEqual(_load_openai_cache(cache_dir, n_blocks=N), original)

    def test_no_tmp_files_left_after_flush(self):
        """No staging .tmp files remain after a successful flush."""
        with tempfile.TemporaryDirectory() as cache_dir:
            _flush_openai_cache(cache_dir, {i: i for i in range(N)}, n_blocks=N)
            tmp_files = [f for f in os.listdir(cache_dir) if f.endswith(".tmp")]
            self.assertEqual(tmp_files, [])

    def test_empty_cache_db_writes_nothing(self):
        """Flushing an empty cache_db creates no files."""
        with tempfile.TemporaryDirectory() as cache_dir:
            _flush_openai_cache(cache_dir, {}, n_blocks=N)
            self.assertEqual(os.listdir(cache_dir), [])

    def test_periodic_flush_every_n_blocks(self):
        """Simulates the forward-loop pattern: flush every n_blocks new entries."""
        with tempfile.TemporaryDirectory() as cache_dir:
            cache_db: dict = {}
            pending = 0
            total = N * 3  # 3 full flush cycles
            for pid in range(total):
                cache_db[pid] = pid
                pending += 1
                if pending % N == 0:
                    _flush_openai_cache(cache_dir, cache_db, n_blocks=N)
                    pending = 0
            # Final flush for any remainder
            if pending:
                _flush_openai_cache(cache_dir, cache_db, n_blocks=N)
            reloaded = _load_openai_cache(cache_dir, n_blocks=N)
            self.assertEqual(reloaded, cache_db)


if __name__ == "__main__":
    unittest.main()
