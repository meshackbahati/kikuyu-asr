"""Offline tests for the pure-Python parts of the pipeline."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import metrics
import text
from vocab import read_vocab

KIKUYU_SAMPLE = (
    "Ngai mwihi wa kugũtirũka oyothe. Thii iri na ĩhũũ! Ekega nini? "
    "Kikuyu gũkũrũ, mwaka mũmwe."
)


class TestText(unittest.TestCase):
    def test_normalize_lowercases_and_strips_punctuation(self):
        self.assertEqual(text.normalize_text("Mwaka mũmwe!"), "mwaka mũmwe")

    def test_normalize_keeps_kikuyu_diacritics(self):
        normalized = text.normalize_text("ĩhũũ, ũcũgĩ")
        self.assertEqual(normalized, "ĩhũũ ũcũgĩ")

    def test_normalize_maps_curly_apostrophes_to_ascii(self):
        self.assertEqual(text.normalize_text("nyina\u2019yake"), "nyina'yake")

    def test_normalize_collapses_whitespace(self):
        self.assertEqual(text.normalize_text("  a\t\n b  "), "a b")

    def test_normalize_removes_sentence_punctuation(self):
        self.assertEqual(text.normalize_text("hello, world; again!"), "hello world again")

    def test_out_of_vocabulary_detection(self):
        vocab = {"a": 0, "b": 1, "|": 2}
        self.assertTrue(text.has_out_of_vocabulary("a3", vocab))
        self.assertFalse(text.has_out_of_vocabulary("ab", vocab))

    def test_character_coverage_counts_missing(self):
        vocab = {"a": 0, "b": 1}
        report = text.character_coverage(["ab cd", "x9"], vocab)
        self.assertEqual(report["total_characters"], 6)
        self.assertEqual(report["out_of_vocabulary_characters"], 4)
        self.assertIn("9", report["missing"])
        self.assertIn("c", report["missing"])
        self.assertIn("d", report["missing"])
        self.assertIn("x", report["missing"])

    def test_no_crash_on_non_string(self):
        self.assertEqual(text.normalize_text(None), "")


class TestMetrics(unittest.TestCase):
    def test_edit_distance_identical(self):
        self.assertEqual(metrics.edit_distance(["a"], ["a"]), 0)

    def test_edit_distance_substitution(self):
        self.assertEqual(metrics.edit_distance(["a", "b"], ["a", "c"]), 1)

    def test_edit_distance_insertion_deletion(self):
        self.assertEqual(metrics.edit_distance(["a"], ["a", "b"]), 1)
        self.assertEqual(metrics.edit_distance(["a", "b"], ["a"]), 1)

    def test_wer_corpus(self):
        # 3 reference words total, one substitution
        wer = metrics.word_error_rate(["a b c", "x y"], ["a b c", "x z"])
        self.assertAlmostEqual(wer, 1 / 5)

    def test_wer_empty_hypothesis(self):
        self.assertAlmostEqual(metrics.word_error_rate(["a b"], [""]), 1.0)

    def test_cer(self):
        self.assertAlmostEqual(metrics.character_error_rate(["abc"], ["abd"]), 1 / 3)


class TestVocab(unittest.TestCase):
    def _kik(self):
        return Path("/tmp/opencode/kik.txt")

    def test_read_vocab_35_tokens_blank_first(self):
        if not self._kik().exists():
            self.skipTest("kikuyu vocabulary fixture not present")
        vocab = read_vocab(str(self._kik()))
        self.assertEqual(len(vocab), 35)
        self.assertEqual(vocab["|"], 0)
        self.assertEqual(vocab["a"], 1)
        self.assertIn("ĩ", vocab)
        self.assertIn("ũ", vocab)
        self.assertEqual(sorted(vocab.values()), list(range(35)))

    def test_read_vocab_json_roundtrip(self):
        if not self._kik().exists():
            self.skipTest("kikuyu vocabulary fixture not present")
        vocab = read_vocab(str(self._kik()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vocab.json"
            path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
            reloaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(reloaded, vocab)


if __name__ == "__main__":
    unittest.main()
