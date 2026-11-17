"""Validation selection, frozen candidates, one test pass. No model downloads."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from training_resources import start_monitor, check_training_peak as check_peak
start_monitor("classification")
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from audio import save, load_lines, sha
from pipeline import normalize, SEED
from run import event
ROOT = Path(__file__).resolve().parent

def fit(text, labels, preprocess=True):
    vector = TfidfVectorizer(ngram_range=(1, 2), max_features=24000, min_df=2, sublinear_tf=True, dtype=np.float32, lowercase=False)
    matrix = vector.fit_transform([normalize(t) for t in text] if preprocess else text)
    model = LogisticRegression(C=1, max_iter=300, random_state=SEED)
    model.fit(matrix, labels)
    check_peak()
    return vector, model, matrix

def features(vector, rows, field, preprocess=True):
    return vector.transform([normalize(r[field]) if preprocess else r[field] for r in rows])

def metrics(labels, probability):
    predictions = np.array(["negative", "positive"])[probability.argmax(axis=1)]
    target = np.asarray(labels)
    score = (predictions == target).astype(np.float64)
    rng = np.random.default_rng(SEED)
    bootstrap = [float(np.mean(rng.choice(score, size=len(score), replace=True))) for _ in range(2000)]
    return {"accuracy": float(accuracy_score(target, predictions)), "accuracy_ci95": [float(v) for v in np.percentile(bootstrap, [2.5, 97.5])], "macro_f1": float(f1_score(target, predictions, average="macro")), "confusion_matrix": confusion_matrix(target, predictions, labels=["negative", "positive"]).tolist()}

def main():
    np.random.seed(SEED)
    splits = load_lines(ROOT/"data/splits.jsonl")
    audio = load_lines(ROOT/"data/audio-manifest.jsonl")
    train = [r for r in splits if r["split"] == "train"]
    validation = [r for r in audio if r["split"] == "validation"]
    extra = [r for r in audio if r["split"] == "train"]
    labels = [r["label"] for r in train]
    validation_labels = [r["label"] for r in validation]
    original = [r["text"] for r in train]
    raw_vector, raw_model, _ = fit(original, labels, preprocess=False)
    raw_accuracy = float(accuracy_score(validation_labels, raw_model.predict(features(raw_vector, validation, "transcript", False))))
    del raw_vector, raw_model, _
    candidates = {}
    val_scores = {}
    for name, texts, targets in (("text_only", original, labels), ("enriched", original+[r["transcript"] for r in extra], labels+[r["label"] for r in extra])):
        vector, model, matrix = fit(texts, targets)
        probabilities = model.predict_proba(features(vector, validation, "transcript"))
        assert list(model.classes_) == ["negative", "positive"]
        val_scores[name] = float(accuracy_score(validation_labels, model.classes_[probabilities.argmax(axis=1)]))
        candidates[name] = (vector, model, matrix, targets)
    chosen = "enriched" if val_scores["enriched"] > val_scores["text_only"] else "text_only"
    vector, model, matrix, targets = candidates[chosen]
    nb = MultinomialNB(alpha=1)
    nb.fit(matrix, targets)
    validation_features = features(vector, validation, "transcript")
    lr_prob = model.predict_proba(validation_features)
    nb_prob = nb.predict_proba(validation_features)
    weights = {}
    for weight in (1., .75, .5, .25, 0.):
        probability = weight*lr_prob+(1-weight)*nb_prob
        weights[str(weight)] = float(accuracy_score(validation_labels, model.classes_[probability.argmax(axis=1)]))
    best_weight = max(weights, key=weights.get)
    selected_weight = float(best_weight) if weights[best_weight] > weights["1.0"] else 1.
    mixed_weight = max((.75, .5, .25), key=lambda value: weights[str(value)])
    shuffled = list(targets)
    np.random.default_rng(SEED).shuffle(shuffled)
    control = LogisticRegression(C=1, max_iter=300, random_state=SEED)
    control.fit(matrix, shuffled)
    shuffled_accuracy = float(accuracy_score(validation_labels, control.predict(validation_features)))
    save(ROOT/"results/shuffled-control.json", {"accuracy": shuffled_accuracy, "expected_range": [.4, .6], "pass": .4 <= shuffled_accuracy <= .6, "split": "validation", "test_used": False})
    selection = {"seed": SEED, "preprocessing": {"method": "normalize_lower_yo_letters", "raw_validation_accuracy": raw_accuracy, "normalized_validation_accuracy": val_scores["text_only"]}, "NH-7": {"validation_accuracy": val_scores, "selected": chosen}, "NH-8": {"validation_weights": weights, "selected_lr_weight": selected_weight, "strict_validation_gain": weights[str(selected_weight)] > weights["1.0"], "best_mixed_lr_weight": mixed_weight}, "input_audio_sha256": sha(ROOT/"data/audio-manifest.jsonl"), "input_splits_sha256": sha(ROOT/"data/splits.jsonl"), "test_used_for_selection": False, "configuration": {"vectorizer": "word TF-IDF", "ngram_range": [1, 2], "max_features": 24000, "min_df": 2, "sublinear_tf": True, "LR_C": 1, "LR_max_iter": 300, "NB_alpha": 1}, "acceptance_plan_sha256": sha(ROOT/"tests/acceptance-plan.md")}
    save(ROOT/"results/model-selection.json", selection)
    event("model_frozen", selection=selection)
    check_peak()
    test = [r for r in audio if r["split"] == "test"]
    assert len(test) == 600
    marker = ROOT/"results/test-started.json"
    with marker.open("x") as f:
        json.dump({"selection_sha256": sha(ROOT/"results/model-selection.json"), "evaluations": 1}, f)
    event("test_started", examples=len(test))
    test_labels = [r["label"] for r in test]
    all_metrics, probability_sets = {}, {}
    for field in ("transcript", "text"):
        x = features(vector, test, field)
        lr = model.predict_proba(x)
        bayes = nb.predict_proba(x)
        ensemble = selected_weight*lr+(1-selected_weight)*bayes
        probabilities = {"lr": lr, "nb": bayes, "ensemble": mixed_weight*lr+(1-mixed_weight)*bayes, "selected": ensemble}
        all_metrics[field] = {name: metrics(test_labels, probability) for name, probability in probabilities.items()}
        probability_sets[field] = probabilities
    output = ROOT/"results/test-predictions.jsonl"
    with output.open("x") as f:
        for i, row in enumerate(test):
            result = {key: row[key] for key in ("id", "text", "transcript", "label", "voice", "noisy")}
            for field in ("transcript", "text"):
                values = probability_sets[field]["selected"][i]
                result[field+"_prediction"] = str(model.classes_[values.argmax()])
                result[field+"_positive_probability"] = float(values[1])
            f.write(json.dumps(result, ensure_ascii=False)+"\n")
    save(ROOT/"results/final-evaluation.json", {"selection": selection, "test": all_metrics, "test_evaluations": 1, "shuffled_control_accuracy": shuffled_accuracy})
    event("test_finished", prediction_sha256=sha(output))
    check_peak()

if __name__ == "__main__":
    main()
