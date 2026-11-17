"""Intrinsic ASR quality only. Never train, predict sentiment, or select a model."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audio import load_lines
from summarize import speech_scores
from run import event

rows = load_lines(ROOT/"data/audio-manifest.jsonl")
groups = {"all": rows}
for field in ("split", "voice", "noisy"):
    for value in sorted({r[field] for r in rows}, key=str):
        groups[field+"/"+str(value)] = [r for r in rows if r[field] == value]
scores = {key: speech_scores(items) for key, items in groups.items()}
(ROOT/"results/asr-quality.json").write_text(json.dumps(scores, indent=2)+"\n")
event("intrinsic_asr_quality", classifier_test_evaluated=False, used_for_model_selection=False)
print(json.dumps(scores))
