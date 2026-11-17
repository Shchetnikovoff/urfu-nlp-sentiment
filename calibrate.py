"""Real train-only fit for memory calibration; no validation or test scoring."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from training_resources import start_monitor, check_training_peak
start_monitor("calibration")
import json
from pathlib import Path
import random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from audio import load_lines, save
from pipeline import normalize, SEED

ROOT = Path(__file__).resolve().parent
rows = load_lines(ROOT/"data/splits.jsonl")
audio = load_lines(ROOT/"data/audio-manifest.jsonl")
train = [r for r in rows if r["split"] == "train"]
rng = random.Random(SEED)
sample = []
for label in ("negative", "positive"):
    sample.extend(rng.sample([r for r in train if r["label"] == label], 10000))
assert len(sample) == 20000 and all(r["split"] == "train" for r in sample)
vector = TfidfVectorizer(ngram_range=(1, 2), max_features=24000, min_df=2, sublinear_tf=True, dtype=np.float32, lowercase=False)
x = vector.fit_transform([normalize(r["text"]) for r in sample])
model = LogisticRegression(C=1, max_iter=300, random_state=SEED)
model.fit(x, [r["label"] for r in sample])
stats = check_training_peak()
maximum_texts = len(train)+sum(r["split"] == "train" for r in audio)
result = dict(stats, sample_texts=len(sample), full_texts_upper_bound=maximum_texts, scale_factor=maximum_texts/len(sample), scaled_peak_rss_bytes=stats["self_peak_rss_bytes"]*maximum_texts/len(sample), required_headroom_bytes=1.5*stats["self_peak_rss_bytes"]*maximum_texts/len(sample), features=x.shape[1], seed=SEED, only_train=True, model_selection_performed=False, test_evaluated=False, hard_cap_bytes=1000000000)
save(ROOT/"results/training-calibration.json", result)
print(json.dumps(result))
