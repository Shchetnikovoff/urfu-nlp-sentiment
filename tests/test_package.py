"""Only invented fixtures; no speech libraries, training, or network access."""
import ast
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(os.environ.get("NLP_PACK_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def fixture(path):
    rows = [("fictional bright sample alpha", "positive"), ("fictional broken sample beta", "negative"),
            ("fictional bot"+chr(64)+"example.invalid", "positive"),
            ("fictional "+"+"+"7"+"0"*10, "negative"),
            ("fictional https://example.invalid/fixture", "positive"),
            ("fictional "+chr(64)+"fixture_user", "positive"),
            ("fictional Иван", "negative"), ("fictional neutral sample", "neutral")]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["review", "sentiment"])
        writer.writerows(rows)
    return rows[:2]

class RedContract(unittest.TestCase):
    def test_paths(self):
        forbidden = re.compile("/" + r"(?:Users|home|opt|usr|private|var|tmp|Volumes)/|~" + "/" + "|" + "Dan" + "VM" + "|" + "Ku" + "buntu", re.I)
        hits = []
        for path in ROOT.rglob("*"):
            if path.is_file() and not any(part.startswith(".fixture-") for part in path.relative_to(ROOT).parts) and path.suffix in {".py", ".md", ".json", ".txt"}:
                if forbidden.search(path.read_text()):
                    hits.append(str(path.relative_to(ROOT)))
        self.assertEqual(hits, [])

    def test_filter_sha(self):
        with tempfile.TemporaryDirectory(prefix=".fixture-", dir=ROOT/"tests") as folder:
            folder = Path(folder)
            source, output, report = folder/"input.tsv", folder/"output.tsv", folder/"report.txt"
            expected = fixture(source)
            result = subprocess.run([sys.executable, str(ROOT/"tools/pii_filter.py"), str(source), str(output), str(report)], check=True, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            digest = hashlib.sha256(output.read_bytes()).hexdigest()
            self.assertIn("filtered sha256 "+digest, report.read_text())
            with output.open() as f:
                self.assertEqual([tuple(row) for row in list(csv.reader(f, delimiter="\t"))[1:]], expected)

class PackageContract(unittest.TestCase):
    def test_split_and_wer(self):
        p = load("pipeline_fixture", ROOT/"pipeline.py")
        rows = [{"id": str(i), "text": "fictional "+split+" "+label, "split": split, "label": label}
                for i, (split, label) in enumerate(( (s, l) for s in ("train", "validation", "test") for l in ("positive", "negative") ))]
        p.check_splits(rows)
        with self.assertRaises(AssertionError):
            p.check_splits(rows+[dict(rows[-1], split="train")])
        self.assertAlmostEqual(p.wer("one two three", "one other three four"), 2/3)
        self.assertEqual(p.wer("Ёж, ёлка!", "еж елка"), 0)

    def test_no_transformers(self):
        p = load("pipeline_fixture", ROOT/"pipeline.py")
        p.check_dependencies((ROOT/"requirements.txt").read_text())
        p.check_source()
        for path in ROOT.rglob("*.py"):
            tree = ast.parse(path.read_text())
            names = [alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
            names += [(node.module or "").split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
            self.assertFalse(set(names) & {"torch", "transformers", "sentence_transformers"})

    def test_portable_config(self):
        config = load("portable_config_fixture", ROOT/"config.py")
        self.assertEqual(config.INPUT, ROOT/"inputs")
        self.assertEqual(config.PYTHON, sys.executable)
        with patch.dict(os.environ, {"NLP_HW3_DATA": "fictional-input-root"}):
            changed = load("override_config_fixture", ROOT/"config.py")
            self.assertEqual(changed.INPUT, Path("fictional-input-root").resolve())

    def test_fetch_fixture(self):
        fetch = load("fetch_fixture", ROOT/"tools/fetch_inputs.py")
        with tempfile.TemporaryDirectory(prefix=".fixture-", dir=ROOT/"tests") as folder:
            folder = Path(folder)
            source = folder/"invented.tsv"
            fixture(source)
            payload = source.read_bytes()
            filtered = folder/"expected.tsv"
            subprocess.run([sys.executable, str(ROOT/"tools/pii_filter.py"), str(source), str(filtered), str(folder/"expected-report.txt")], check=True, capture_output=True)
            expected = hashlib.sha256(filtered.read_bytes()).hexdigest()
            entries = [{"path": "rureviews/source.csv", "url": "https://example.invalid/fixture", "sha256": hashlib.sha256(payload).hexdigest()}]
            def download(url, path):
                path.write_bytes(payload)
            with patch("urllib.request.urlopen", side_effect=AssertionError("network forbidden")):
                fetch.fetch_inputs(folder/"inputs", entries, expected, downloader=download)
            target = folder/"inputs/rureviews/rureviews-posneg-filtered.tsv"
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), expected)

    def test_corruption(self):
        fetch = load("fetch_corruption", ROOT/"tools/fetch_inputs.py")
        with tempfile.TemporaryDirectory(prefix=".fixture-", dir=ROOT/"tests") as folder:
            folder = Path(folder)
            target = folder/"inputs"
            target.mkdir()
            (target/"keep.txt").write_text("existing user input")
            entries = [{"path": "fixture.bin", "url": "https://example.invalid/fixture", "sha256": hashlib.sha256(b"expected fixture").hexdigest()}]
            def corrupted(url, path):
                path.write_bytes(b"expected fixture"+b"!")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                fetch.fetch_inputs(target, entries, "0"*64, downloader=corrupted)
            self.assertEqual((target/"keep.txt").read_text(), "existing user input")
            self.assertFalse((target/"fixture.bin").exists())

    def test_manifest(self):
        path = ROOT/"PUBLISH-MANIFEST.txt"
        if not path.exists():
            self.skipTest("manifest generated after initial GREEN")
        entries = {}
        for line in path.read_text().splitlines():
            digest, name = line.split("  ", 1)
            self.assertNotIn(name, entries)
            self.assertFalse(Path(name).is_absolute())
            self.assertNotIn("..", Path(name).parts)
            entries[name] = digest
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(), digest)
        files = {str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and not any(part.startswith(".fixture-") or part in {".git", "__pycache__"} for part in p.relative_to(ROOT).parts)}
        self.assertEqual(files, set(entries)|{"PUBLISH-MANIFEST.txt"})


class AdditionalContract(unittest.TestCase):

    def test_archive_fixture(self):
        self.archive_case("model/fixture.bin", should_pass=True)

    def test_archive_escape_rejected(self):
        self.archive_case("../escape.bin", should_pass=False)

    def archive_case(self, member, should_pass):
        import io
        import zipfile
        fetch = load("archive_fixture", ROOT/"tools/fetch_inputs.py")
        with tempfile.TemporaryDirectory(prefix=".fixture-", dir=ROOT/"tests") as folder:
            folder = Path(folder)
            source = folder/"invented.tsv"
            fixture(source)
            raw = source.read_bytes()
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr(member, b"invented archive content")
            zipped = buffer.getvalue()
            entries = [
                {"path": "rureviews/source.csv", "url": "https://example.invalid/source", "sha256": hashlib.sha256(raw).hexdigest()},
                {"path": "vosk/fixture.zip", "url": "https://example.invalid/archive", "sha256": hashlib.sha256(zipped).hexdigest(), "unpack": True}]
            expected = hashlib.sha256(b"review\tsentiment\r\nfictional bright sample alpha\tpositive\r\nfictional broken sample beta\tnegative\r\n").hexdigest()
            def downloaded(url, target):
                target.write_bytes(raw if url.endswith("source") else zipped)
            if should_pass:
                fetch.fetch_inputs(folder/"inputs", entries, expected, downloader=downloaded)
                self.assertEqual((folder/"inputs/vosk/model/fixture.bin").read_bytes(), b"invented archive content")
            else:
                with self.assertRaisesRegex(ValueError, "Unsafe input path"):
                    fetch.fetch_inputs(folder/"inputs", entries, expected, downloader=downloaded)
                self.assertFalse((folder/"inputs").exists())
                self.assertFalse((folder/"escape.bin").exists())

    def test_filtered_sha_mismatch(self):
        fetch = load("filtered_sha_fixture", ROOT/"tools/fetch_inputs.py")
        with tempfile.TemporaryDirectory(prefix=".fixture-", dir=ROOT/"tests") as folder:
            folder = Path(folder)
            source = folder/"invented.tsv"
            fixture(source)
            payload = source.read_bytes()
            entries = [{"path": "rureviews/source.csv", "url": "https://example.invalid/fixture", "sha256": hashlib.sha256(payload).hexdigest()}]
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                fetch.fetch_inputs(folder/"inputs", entries, "0"*64, downloader=lambda url, target: target.write_bytes(payload))
            self.assertFalse((folder/"inputs").exists())

    def test_download_failure(self):
        fetch = load("download_failure_fixture", ROOT/"tools/fetch_inputs.py")
        with tempfile.TemporaryDirectory(prefix=".fixture-", dir=ROOT/"tests") as folder:
            destination = Path(folder)/"inputs"
            entries = [{"path": "rureviews/source.csv", "url": "https://example.invalid/fixture", "sha256": "0"*64}]
            def unavailable(url, target):
                raise OSError("invented unavailable input")
            with self.assertRaises(OSError):
                fetch.fetch_inputs(destination, entries, "0"*64, downloader=unavailable)
            self.assertFalse(destination.exists())

    def test_pre_publish_corruption(self):
        checker = load("checker_fixture", ROOT/"tools/check_package.py")
        with tempfile.TemporaryDirectory(prefix=".fixture-", dir=ROOT/"tests") as folder:
            folder = Path(folder)
            candidate = folder/"candidate"
            shutil.copytree(ROOT, candidate, ignore=shutil.ignore_patterns(".fixture-*", "__pycache__", ".git"))
            reference = folder/"reference.jsonl"
            reference.write_text(json.dumps({"text": chr(0x451)})+"\n")
            result = checker.check(candidate, [reference])
            self.assertEqual(len(result["normalization_exceptions"]), 2)
            original = (candidate/"README.md").read_text()
            mutations = [
                (chr(0x451), "Reference text", {"text": chr(0x451)}),
                ("fictional unique review sentinel phrase", "Reference text", {"text": "fictional unique review sentinel phrase"}),
                ("+"+"7"+"0"*10, "Secret/contact", {"text": chr(0x451)}),
                ("sk"+"-"+"z"*35, "Secret/contact", {"text": chr(0x451)})]
            for value, expected, record in mutations:
                with self.subTest(expected=expected):
                    (candidate/"README.md").write_text(original+"\n"+value+"\n")
                    reference.write_text(json.dumps(record)+"\n")
                    checker.write_manifest(candidate)
                    with self.assertRaisesRegex(ValueError, expected):
                        checker.check(candidate, [reference])
            (candidate/"README.md").write_text(original)
            pipeline = candidate/"pipeline.py"
            pipeline.write_text(pipeline.read_text().replace("def normalize(text):\n", "def normalize(text):\n    # invented byte-integrity mutation\n"))
            checker.write_manifest(candidate)
            with self.assertRaisesRegex(ValueError, "Normalization implementation changed"):
                checker.check(candidate, [reference])

    def test_relocated_empty_copy(self):
        if os.environ.get("NLP_PACK_RELOCATED") == "1":
            return
        with tempfile.TemporaryDirectory(prefix=".fixture-", dir=ROOT/"tests") as folder:
            folder = Path(folder)
            candidate = folder/"different place"
            shutil.copytree(ROOT, candidate, ignore=shutil.ignore_patterns(".fixture-*", "__pycache__", ".git"))
            cwd = folder/"unrelated working directory"
            cwd.mkdir()
            env = dict(os.environ, NLP_PACK_RELOCATED="1", NLP_PACK_ROOT=str(candidate), PYTHONDONTWRITEBYTECODE="1")
            result = subprocess.run([sys.executable, "-B", str(candidate/"tests/test_package.py")], cwd=cwd, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

if __name__ == "__main__":
    unittest.main(verbosity=2)
