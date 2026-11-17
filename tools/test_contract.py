import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
class Contract(unittest.TestCase):
    def implementation(self):
        path = ROOT / "pipeline.py"
        self.assertTrue(path.exists(), "NH implementation missing on empty scaffold")
        spec = importlib.util.spec_from_file_location("hw3_pipeline", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_nh1_split_disjoint(self):
        p = self.implementation()
        with (ROOT/"data/splits.jsonl").open() as source:
            rows = [json.loads(line) for line in source]
        p.check_splits(rows)
        with self.assertRaises(AssertionError):
            p.check_splits(rows + [dict(next(r for r in rows if r["split"] == "test"), split="train")])

    def test_nh3_hand_wer(self):
        p = self.implementation()
        self.assertEqual(p.edit_distance("a b c".split(), "a x c d".split()), 2)
        self.assertAlmostEqual(p.wer("раз два три", "раз пять три шесть"), 2/3)
        self.assertEqual(p.wer("Ёлка, ёж!", "елка еж"), 0)
        self.assertEqual(p.edit_distance([], ["a"]), 1)
        self.assertEqual(p.edit_distance(["a"], []), 1)

    def test_nh5_no_transformers(self):
        p = self.implementation()
        requirements = ROOT/"requirements.txt"
        self.assertTrue(requirements.is_file(), "pinned dependencies missing")
        p.check_dependencies(requirements.read_text())
        with self.assertRaises(AssertionError):
            p.check_dependencies("transformers==1.0\n")
        with self.assertRaises(AssertionError):
            p.check_dependencies("torch==1.0\n")
        p.check_source()

    def test_nh2_complete_manifest(self):
        p = self.implementation()
        path = ROOT/"data/audio-manifest.jsonl"
        self.assertTrue(path.is_file(), "2200 audio/transcripts have not been generated")
        with path.open() as source:
            rows = [json.loads(line) for line in source]
        with (ROOT/"data/audio-selection.jsonl").open() as source:
            selected = [json.loads(line) for line in source]
        p.check_manifest(rows, selected, ROOT)

if __name__ == "__main__":
    unittest.main(verbosity=2)
