import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import audio

class Resume(unittest.TestCase):
    def test_stage_specific_completion(self):
        self.assertTrue(hasattr(audio, "pending_clips"), "shared stage completion helper missing")
        with tempfile.TemporaryDirectory(dir=ROOT/"tests") as folder:
            base = Path(folder)
            rows = [{"id": "a"}, {"id": "b"}]
            for name in ("a.synth.json", "b.synth.json", "a.encoded.json"):
                (base/name).write_text("{}")
            self.assertEqual(audio.pending_clips(rows, base, "synth"), [])
            self.assertEqual(audio.pending_clips(rows, base, "encode"), [rows[1]])
            self.assertEqual(audio.pending_clips(rows, base, "asr"), rows)
            (base/"a.json").write_text("{}")
            self.assertEqual(audio.pending_clips(rows, base, "asr"), [rows[1]])

if __name__ == "__main__":
    unittest.main(verbosity=2)
