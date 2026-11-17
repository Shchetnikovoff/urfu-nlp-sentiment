"""Deliberately corrupt a local copy; never train when the resource gate is closed."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import check_splits

def main():
    with (ROOT/"data/splits.jsonl").open() as source:
        rows = [json.loads(line) for line in source]
    leak = dict(next(r for r in rows if r["split"] == "test"), split="train")
    corrupted = [*rows, leak]
    fixture = ROOT/"data/control-leaked-splits.jsonl"
    with fixture.open("w") as output:
        for row in corrupted:
            output.write(json.dumps(row, ensure_ascii=False)+"\n")
    with fixture.open() as source:
        copied = [json.loads(line) for line in source]
    try:
        check_splits(copied)
    except AssertionError as error:
        print("OK leak copy detected:", error)
    else:
        raise AssertionError("leak was not detected")
    control = ROOT/"results/shuffled-control.json"
    if control.exists():
        result = json.loads(control.read_text())
        assert result["test_used"] is False and result["split"] == "validation"
        assert .4 <= result["accuracy"] <= .6 and result["pass"], result
        print("OK shuffled-label control from independent fit:", result["accuracy"])
    else:
        print("NOT RUN shuffled-label fit/accuracy: training requires stage resource gate")

if __name__ == "__main__":
    main()
