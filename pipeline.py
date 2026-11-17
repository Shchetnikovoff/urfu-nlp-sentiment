"""Checks for the offline NLP homework. Heavy stages require a resource gate."""
import ast
from collections import Counter, defaultdict
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import wave

from config import ROOT, FFPROBE
SEED = 1727

def normalize(text):
    return " ".join(re.findall("[а-яa-z]+", text.lower().replace("ё", "е")))

def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (left != right)))
        previous = current
    return previous[-1]

def wer(reference, hypothesis):
    words = normalize(reference).split()
    return edit_distance(words, normalize(hypothesis).split()) / max(1, len(words))

def check_splits(rows):
    owners = {}
    counts = Counter()
    labels = defaultdict(set)
    for row in rows:
        text = normalize(row["text"])
        assert text, "empty normalized text"
        assert row["split"] in {"train", "validation", "test"}, "invalid split"
        assert row["label"] in {"positive", "negative"}, "invalid label"
        assert text not in owners, f"normalized text duplicated across/within splits: {row['id']}"
        owners[text] = row["split"]
        counts[row["split"]] += 1
        labels[row["split"]].add(row["label"])
    assert set(counts) == {"train", "validation", "test"}, "missing splits"
    assert all(values == {"positive", "negative"} for values in labels.values()), "missing class"
    return dict(counts)

def check_dependencies(requirements):
    banned = {"transformers", "torch", "sentence-transformers"}
    for line in requirements.splitlines():
        if line.strip() and not line.startswith("#"):
            name = re.split(r"[=<>!~\[; ]", line.strip(), 1)[0].lower().replace("_", "-")
            assert name not in banned, f"forbidden dependency: {name}"
    installed = {d.metadata["Name"].lower().replace("_", "-") for d in importlib.metadata.distributions()}
    assert not (installed & banned), f"forbidden installed packages: {installed & banned}"

def check_source():
    banned = {"transformers", "torch", "sentence_transformers"}
    for path in ROOT.glob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            assert not any(m.split(".")[0] in banned for m in modules), f"forbidden import in {path.name}"

def check_manifest(rows, selected, root=ROOT):
    expected = {r["id"]: r for r in selected}
    assert len(expected) == 2200, "selection size must be 2200 unique texts"
    actual = {r["id"]: r for r in rows}
    assert len(actual) == len(rows) == len(expected), "manifest duplicates/missing clips"
    assert set(actual) == set(expected), "manifest IDs differ from selection"
    counts = Counter()
    noisy_counts = Counter()
    for row in rows:
        source = expected[row["id"]]
        for field in ("text", "label", "split", "voice", "noisy", "target_snr_db"):
            assert row[field] == source[field], f"manifest changed selection field {field}"
        key = (row["split"], row["label"], row["voice"])
        counts[key] += 1
        noisy_counts[key] += bool(row["noisy"])
        assert isinstance(row["transcript"], str), "missing transcript"
        assert row["voice"] in {"denis", "dmitri"}
        if row["noisy"]:
            assert 10 <= row["target_snr_db"] <= 20
            assert abs(row["measured_snr_db"] - row["target_snr_db"]) < .2
        wav_path, ogg_path = root/row["wav"], root/row["ogg"]
        assert wav_path.is_relative_to(root) and ogg_path.is_relative_to(root)
        assert wav_path.is_file() and ogg_path.is_file(), "missing audio file"
        with wave.open(str(wav_path), "rb") as audio:
            assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
            duration = audio.getnframes()/audio.getframerate()
            assert duration > 0 and abs(duration-row["duration_seconds"]) < 1/16000
        probe = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name,sample_rate,channels", "-of", "json", str(ogg_path)], check=True, capture_output=True, text=True)
        stream = json.loads(probe.stdout)["streams"][0]
        assert (stream["codec_name"], int(stream["sample_rate"]), stream["channels"]) == ("opus", 48000, 1)
    for split, n in (("train", 1200), ("validation", 400), ("test", 600)):
        for label in ("positive", "negative"):
            for voice in ("denis", "dmitri"):
                key = split, label, voice
                assert counts[key] == n//4, "unbalanced audio"
                assert noisy_counts[key] == n//4*3//10, "wrong noise share"
    return {"clips": len(rows), "groups": len(counts)}
