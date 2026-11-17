"""Inspect saved predictions with independent formulas; no estimator calls."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
with (ROOT/"results/test-predictions.jsonl").open() as f:
    rows = [json.loads(line) for line in f]
assert len(rows) == 600 and len({r["id"] for r in rows}) == 600
final = json.loads((ROOT/"results/final-evaluation.json").read_text())
output = {}
for field in ("transcript", "text"):
    matrix = [[0, 0], [0, 0]]
    labels = ["negative", "positive"]
    correct = []
    for row in rows:
        true = labels.index(row["label"])
        predicted = labels.index(row[field+"_prediction"])
        matrix[true][predicted] += 1
        correct.append(float(true == predicted))
    accuracy = sum(correct)/len(correct)
    scores = []
    for i in range(2):
        tp = matrix[i][i]
        fp = matrix[1-i][i]
        fn = matrix[i][1-i]
        scores.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    macro_f1 = sum(scores)/2
    rng = np.random.default_rng(1727)
    bootstrap = [float(np.mean(rng.choice(correct, len(correct), replace=True))) for _ in range(2000)]
    ci = [float(v) for v in np.percentile(bootstrap, [2.5, 97.5])]
    expected = final["test"][field]["selected"]
    assert abs(accuracy-expected["accuracy"]) < 1e-12
    assert abs(macro_f1-expected["macro_f1"]) < 1e-12
    assert matrix == expected["confusion_matrix"]
    assert ci == expected["accuracy_ci95"]
    output[field] = {"accuracy": accuracy, "macro_f1": macro_f1, "confusion_matrix": matrix, "accuracy_ci95": ci}
with (ROOT/"tests/run-journal.jsonl").open() as f:
    journal = [json.loads(line) for line in f]
kinds = [row["kind"] for row in journal]
assert kinds.count("test_started") == kinds.count("test_finished") == kinds.count("model_frozen") == 1
assert kinds.index("model_frozen") < kinds.index("test_started") < kinds.index("test_finished")
output["model_selection_and_test_order"] = "OK one frozen selection before one test pass"
(ROOT/"tests/independent-metric-recount.json").write_text(json.dumps(output, ensure_ascii=False, indent=2)+"\n")
print(json.dumps(output))
