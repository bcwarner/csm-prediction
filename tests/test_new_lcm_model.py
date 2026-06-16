"""Unit tests for NewLCMModel collate alignment and forward padding masking.

Run with:
    pytest tests/test_new_lcm_model.py -v
"""

import datetime
import unittest

import polars
import rootutils
import torch

rootutils.setup_root(__file__, pythonpath=True)

from structured.models.new_models import (
    BIRTH_CODE,
    MaskedMSELoss,
    NewLCMModel,
    XValEmbed,
    _note_body,
    _note_metadata,
)


class _MockOntology:
    description_map = {}


class _MockSegmenter:
    """Splits on periods so test text controls sentence count deterministically."""
    @staticmethod
    def split(text):
        return [s.strip() for s in text.split(".") if s.strip()]


class _MockLCMModel:
    """Minimal stub for testing NewLCMModel.collate() without loading any weights."""
    def __init__(self, utilize_notes=False, max_sequence_length=64):
        self.utilize_notes = utilize_notes
        self.no_number_token = -100
        self.max_sequence_length = max_sequence_length
        self.code_to_order = {"End of sequence": 0}
        self.order_to_desc = {0: "End of sequence"}
        self.ontology = _MockOntology()
        if utilize_notes:
            self.segmenter = _MockSegmenter()


def _make_patient_df(rows):
    return polars.DataFrame(
        rows,
        schema={
            "time": polars.Datetime("us"),
            "code": polars.String,
            "numeric_value": polars.Float64,
            "text_value": polars.String,
        },
    )


BIRTH = datetime.datetime(1960, 1, 1)
EVENT1 = datetime.datetime(2010, 3, 15)
NOTE_TIME = datetime.datetime(2020, 6, 1)
EVENT2 = datetime.datetime(2021, 1, 1)


class TestCollateNoteAlignment(unittest.TestCase):
    """Bug 1: multi-sentence notes must not misalign code_orders vs values/ages."""

    def _collate(self, rows, utilize_notes=True, max_sequence_length=64):
        mock = _MockLCMModel(utilize_notes=utilize_notes, max_sequence_length=max_sequence_length)
        patient_df = _make_patient_df(rows)
        output, token_count = NewLCMModel.collate(mock, [{"patient": patient_df}])
        return output, token_count

    def test_no_notes_alignment(self):
        """Baseline: pure EHR sequence has aligned lists."""
        rows = [
            (BIRTH, BIRTH_CODE, None, None),
            (EVENT1, "SNOMED/111", None, None),
            (EVENT2, "SNOMED/222", None, None),
        ]
        output, _ = self._collate(
            [dict(zip(["time", "code", "numeric_value", "text_value"], r)) for r in rows],
            utilize_notes=False,
        )
        self.assertIsNotNone(output)
        co = output["code_order"][0]
        v = output["values"][0]
        a = output["ages"][0]
        self.assertEqual(len(co), len(v), "code_order and values length mismatch")
        self.assertEqual(len(co), len(a), "code_order and ages length mismatch")

    def test_two_sentence_note_alignment(self):
        """A 2-sentence note must produce 2 code_order entries with matching values/ages."""
        rows = [
            {"time": BIRTH, "code": BIRTH_CODE, "numeric_value": None, "text_value": None},
            {"time": EVENT1, "code": "SNOMED/111", "numeric_value": None, "text_value": None},
            # "header\nS1. S2." → _note_body → "S1. S2." → split on "." → ["S1", "S2"]
            {"time": NOTE_TIME, "code": "Note/Note", "numeric_value": None, "text_value": "header\nS1. S2."},
            {"time": EVENT2, "code": "SNOMED/222", "numeric_value": None, "text_value": None},
        ]
        output, _ = self._collate(rows, utilize_notes=True)
        self.assertIsNotNone(output)
        co = output["code_order"][0]
        v = output["values"][0]
        a = output["ages"][0]
        self.assertEqual(len(co), len(v), "code_order and values length mismatch with 2-sentence note")
        self.assertEqual(len(co), len(a), "code_order and ages length mismatch with 2-sentence note")

    def test_two_sentence_note_ages_correct(self):
        """Each sentence in a note must carry the note's timestamp, not the next event's."""
        rows = [
            {"time": BIRTH, "code": BIRTH_CODE, "numeric_value": None, "text_value": None},
            {"time": NOTE_TIME, "code": "Note/Note", "numeric_value": None, "text_value": "header\nS1. S2."},
            {"time": EVENT2, "code": "SNOMED/222", "numeric_value": None, "text_value": None},
        ]
        output, _ = self._collate(rows, utilize_notes=True)
        self.assertIsNotNone(output)

        co = output["code_order"][0]
        ages = output["ages"][0]

        expected_note_age = (NOTE_TIME - BIRTH).days / 365
        expected_event2_age = (EVENT2 - BIRTH).days / 365

        # Sentence positions have negative code_order values
        note_positions = [i for i, c in enumerate(co) if c < 0]
        self.assertEqual(len(note_positions), 2, "Expected 2 sentence positions")

        for pos in note_positions:
            self.assertAlmostEqual(
                ages[pos].item(), expected_note_age, places=2,
                msg=f"Sentence at position {pos} has wrong age"
            )

        # SNOMED/222 follows the note
        snomed_positions = [i for i, c in enumerate(co) if c > 0 and i > note_positions[-1]]
        self.assertTrue(len(snomed_positions) >= 1, "Expected event after note")
        self.assertAlmostEqual(
            ages[snomed_positions[0]].item(), expected_event2_age, places=2,
            msg="Event after note has wrong age"
        )

    def test_single_sentence_note_unchanged(self):
        """A 1-sentence note should behave identically before and after the fix."""
        rows = [
            {"time": BIRTH, "code": BIRTH_CODE, "numeric_value": None, "text_value": None},
            {"time": NOTE_TIME, "code": "Note/Note", "numeric_value": None, "text_value": "header\nOnly one sentence"},
            {"time": EVENT2, "code": "SNOMED/222", "numeric_value": None, "text_value": None},
        ]
        output, _ = self._collate(rows, utilize_notes=True)
        co = output["code_order"][0]
        v = output["values"][0]
        a = output["ages"][0]
        self.assertEqual(len(co), len(v))
        self.assertEqual(len(co), len(a))


class TestMaskedMSELoss(unittest.TestCase):
    """Bug 2: MaskedMSELoss must correctly exclude -100 positions."""

    def setUp(self):
        self.loss_fn = MaskedMSELoss(mask_value=-100, reduction="mean")

    def test_no_masked_positions(self):
        """Without masking, loss equals plain MSE (sum/n == mean)."""
        pred = torch.ones(2, 4, 8)
        target = torch.zeros(2, 4, 8)
        loss = self.loss_fn(pred, target)
        expected = torch.nn.functional.mse_loss(pred, target, reduction="mean")
        self.assertAlmostEqual(loss.item(), expected.item(), places=5)

    def test_all_masked_returns_zero_grad(self):
        """All positions masked → loss is zero (times zero weight sum)."""
        pred = torch.ones(2, 4, 8)
        target = torch.full((2, 4, 8), -100.0)
        loss = self.loss_fn(pred, target)
        self.assertEqual(loss.item(), 0.0)

    def test_masked_positions_excluded(self):
        """Loss over non-masked positions only — masked positions don't shift the value."""
        pred = torch.ones(2, 4, 8)
        # All targets are 2 except one row set to -100
        target = torch.full((2, 4, 8), 2.0)
        target[0, 2, :] = -100.0  # mask this position

        loss_with_mask = self.loss_fn(pred, target)
        # Manually compute expected: MSE of (1 vs 2) = 1.0 for all non-masked positions
        # (2*4 - 1) * 8 = 56 elements with value 1.0, 8 elements masked
        # mse_loss with reduction="mean": mean over non-zero weights
        # weight * (target - pred)^2 = 1 * (2-1)^2 = 1.0 per non-masked element
        # Expected mean = 1.0
        self.assertAlmostEqual(loss_with_mask.item(), 1.0, places=5)


class TestXValEmbedPaddingBehavior(unittest.TestCase):
    """Demonstrate that XValEmbed maps no_number_token to zeros, not -100."""

    def test_no_number_token_embeds_to_zero(self):
        embed = XValEmbed(8, no_number_token=-100)
        numbers = torch.tensor([-100.0, -100.0, 1.0])
        encoded = embed.encode(numbers)
        self.assertTrue((encoded[0] == 0).all(), "no_number_token should encode to all-zeros")
        self.assertTrue((encoded[1] == 0).all(), "no_number_token should encode to all-zeros")
        self.assertFalse((encoded[2] == 0).all(), "real value should not encode to all-zeros")

    def test_masked_mse_does_not_mask_zeros(self):
        """Without the forward fix, zero-embedded padding contributes to loss."""
        loss_fn = MaskedMSELoss(mask_value=-100, reduction="mean")
        pred = torch.ones(1, 4, 8)
        # Simulate what happens without the fix: padding position encoded as zeros
        target = torch.zeros(1, 4, 8)  # zeros, NOT -100
        loss = loss_fn(pred, target)
        # Loss is non-zero — padding position is NOT masked
        self.assertGreater(loss.item(), 0.0)


class TestForwardPaddingMask(unittest.TestCase):
    """Bug 2 fix: forward must set value/age labels to -100 at padding positions."""

    def test_padding_positions_set_to_minus100(self):
        """Simulate the label-masking logic in forward and verify padding is -100 post-shift."""
        batch_size, seq_len, d_embed = 2, 8, 4

        # code_order: trailing zeros are padding
        code_order = torch.tensor([
            [1, 2, 3, 0, 0, 0, 0, 0],  # 3 real events
            [1, 2, 3, 4, 5, 6, 0, 0],  # 6 real events
        ])
        padding_mask = code_order == 0  # (batch, seq)

        # Simulate encoder embeddings (random non-zero, non -100)
        value_embeds = torch.rand(batch_size, seq_len, d_embed) + 0.1
        age_embeds = torch.rand(batch_size, seq_len, d_embed) + 0.1

        # Apply the fix
        value_labels = value_embeds.clone()
        value_labels[padding_mask] = -100
        value_labels = value_labels[:, 1:, :]  # shift

        age_labels = age_embeds.clone()
        age_labels[padding_mask] = -100
        age_labels = age_labels[:, 1:, :]  # shift

        # After shift, position j corresponds to original position j+1.
        # Mask at shifted position j = original padding_mask[:, j+1].
        shifted_padding = padding_mask[:, 1:]

        self.assertTrue(
            (value_labels[shifted_padding] == -100).all(),
            "Value labels at padding positions should be -100 after shift"
        )
        self.assertTrue(
            (age_labels[shifted_padding] == -100).all(),
            "Age labels at padding positions should be -100 after shift"
        )
        # Non-padding positions should not be -100
        self.assertFalse(
            (value_labels[~shifted_padding] == -100).any(),
            "Non-padding value label positions should not be -100"
        )

    def test_masked_mse_excludes_padding_after_fix(self):
        """With the fix applied, MaskedMSELoss correctly ignores padding positions."""
        loss_fn = MaskedMSELoss(mask_value=-100, reduction="mean")
        batch_size, seq_len, d_embed = 2, 6, 4

        pred = torch.ones(batch_size, seq_len, d_embed)

        # Targets: 2.0 at real positions, -100 at padding (as the fix produces)
        target = torch.full((batch_size, seq_len, d_embed), 2.0)
        target[:, 4:, :] = -100.0  # last 2 positions are padding

        loss = loss_fn(pred, target)
        # All real positions have (1-2)^2 = 1.0 → expected mean = 1.0
        self.assertAlmostEqual(loss.item(), 1.0, places=5)


class TestNoteBodyMetadata(unittest.TestCase):
    """Item 1: _note_body and _note_metadata parsing."""

    def test_note_body_strips_header(self):
        self.assertEqual(_note_body('{"type": "note"}\nActual content'), "Actual content")

    def test_note_body_multiline(self):
        self.assertEqual(_note_body("header\nLine one\nLine two"), "Line one\nLine two")

    def test_note_body_no_newline(self):
        """No newline → entire string is returned as-is (no header to strip)."""
        self.assertEqual(_note_body("no header here"), "no header here")

    def test_note_body_empty(self):
        self.assertEqual(_note_body(""), "")

    def test_note_body_none(self):
        self.assertEqual(_note_body(None), "")

    def test_note_metadata_parses_json(self):
        meta = _note_metadata('{"author": "dr_smith"}\nbody')
        self.assertEqual(meta, {"author": "dr_smith"})

    def test_note_metadata_no_header(self):
        self.assertEqual(_note_metadata("plain text"), {})

    def test_note_metadata_invalid_json(self):
        self.assertEqual(_note_metadata("not json\nbody"), {})


class TestCollateLeftTruncation(unittest.TestCase):
    """Item 2: truncation keeps the LAST N events, not the first N."""

    def test_truncation_keeps_last_events(self):
        max_seq = 3
        mock = _MockLCMModel(utilize_notes=False, max_sequence_length=max_seq)

        # 5 distinct codes; after truncation we expect the last 3
        codes = ["SNOMED/001", "SNOMED/002", "SNOMED/003", "SNOMED/004", "SNOMED/005"]
        rows = [{"time": BIRTH, "code": BIRTH_CODE, "numeric_value": None, "text_value": None}] + [
            {"time": BIRTH + datetime.timedelta(days=i + 1), "code": c, "numeric_value": None, "text_value": None}
            for i, c in enumerate(codes)
        ]
        patient_df = _make_patient_df(rows)
        output, _ = NewLCMModel.collate(mock, [{"patient": patient_df}])
        self.assertIsNotNone(output)

        # code_order list entries for the 5 SNOMED codes are assigned in order of first
        # appearance; we just verify the truncated sequence length and that the orders
        # corresponding to the first two codes are absent.
        co = output["code_order"][0]
        self.assertEqual(len(co), max_seq)

        # Orders for the first two SNOMED codes should not appear (they were truncated away).
        order_snomed001 = mock.code_to_order.get("SNOMED/001")
        order_snomed002 = mock.code_to_order.get("SNOMED/002")
        self.assertNotIn(order_snomed001, co)
        self.assertNotIn(order_snomed002, co)


class TestAutoregressiveShift(unittest.TestCase):
    """Item 3: label shift — label[j] must equal encoder embedding at position j+1."""

    def test_shift_aligns_label_to_next_position(self):
        batch, seq, dim = 1, 6, 4
        # Use distinguishable embeddings so misalignment is detectable
        encoder_embeds = torch.arange(seq, dtype=torch.float).unsqueeze(0).unsqueeze(-1).expand(batch, seq, dim).clone()

        # Simulate what forward does
        labels = encoder_embeds[:, 1:, :]   # (batch, seq-1, dim)
        predictions = encoder_embeds[:, :-1, :]  # (batch, seq-1, dim) — stand-in for decoder output

        for j in range(seq - 1):
            # label at position j should equal encoder value at position j+1
            self.assertTrue(
                (labels[:, j, :] == encoder_embeds[:, j + 1, :]).all(),
                f"Label at position {j} should equal encoder embed at position {j+1}"
            )

    def test_shift_lengths_match(self):
        """Prediction and label tensors must have the same sequence length after shift."""
        batch, seq, dim = 2, 8, 16
        encoder_embeds = torch.randn(batch, seq, dim)
        decoder_output = torch.randn(batch, seq, dim)

        labels = encoder_embeds[:, 1:, :]
        predictions = decoder_output[:, :-1, :]
        self.assertEqual(predictions.shape, labels.shape)


class TestCollateEmptyPatient(unittest.TestCase):
    """Item 5: collate must return (None, 0) for a patient with no events."""

    def _empty_patient_df(self):
        return polars.DataFrame(
            schema={
                "time": polars.Datetime("us"),
                "code": polars.String,
                "numeric_value": polars.Float64,
                "text_value": polars.String,
            }
        )

    def test_empty_dataframe_returns_none(self):
        mock = _MockLCMModel(utilize_notes=False)
        output, token_count = NewLCMModel.collate(mock, [{"patient": self._empty_patient_df()}])
        self.assertIsNone(output)
        self.assertEqual(token_count, 0)

    def test_notes_only_patient_with_notes_disabled_returns_none(self):
        """All rows are Note/Note but utilize_notes=False → every row is skipped → None."""
        mock = _MockLCMModel(utilize_notes=False)
        rows = [
            {"time": NOTE_TIME, "code": "Note/Note", "numeric_value": None, "text_value": "header\nsome text."},
            {"time": NOTE_TIME, "code": "Note/Note", "numeric_value": None, "text_value": "header\nmore text."},
        ]
        patient_df = _make_patient_df(rows)
        output, token_count = NewLCMModel.collate(mock, [{"patient": patient_df}])
        self.assertIsNone(output)
        self.assertEqual(token_count, 0)


if __name__ == "__main__":
    unittest.main()
