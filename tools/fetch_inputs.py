"""Explicit public input retrieval. Offline tests inject the downloader."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import INPUT
SOURCES = [
  {
    "path": "rureviews/source.csv",
    "url": "https://raw.githubusercontent.com/sismetanin/rureviews/master/women-clothing-accessories.3-class.balanced.csv",
    "sha256": "db226708d966a1506560136ef85b33ea326eaf6119465d4b1edb5bf9395330fd"
  },
  {
    "path": "vosk/vosk-model-small-ru-0.22.zip",
    "url": "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip",
    "sha256": "961d5ff98a17f4aa6de69864d0aa71fa5bac682301d2b5d17a3f24c5c99a46d4",
    "unpack": True
  },
  {
    "path": "piper/denis-ru_RU-denis-medium.onnx",
    "url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx",
    "sha256": "879bc365cb14d1380e3f5ed6044162ccf54c99f6161871569b7f830aec3ce841"
  },
  {
    "path": "piper/denis-ru_RU-denis-medium.onnx.json",
    "url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx.json",
    "sha256": "e4fb4ab60262d1ab802c8c39301976c4135e545bc834a33c6eedc1f764df3bd6"
  },
  {
    "path": "piper/denis-MODEL_CARD",
    "url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/denis/medium/MODEL_CARD",
    "sha256": "917110d5056810771fd3daea2644bbadf1341816b7631f2043b33be245903432"
  },
  {
    "path": "piper/dmitri-ru_RU-dmitri-medium.onnx",
    "url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx",
    "sha256": "9ed9941bac7373f2ec1be36627e0e71a349a59ca5522d4363fd50701db05193a"
  },
  {
    "path": "piper/dmitri-ru_RU-dmitri-medium.onnx.json",
    "url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/dmitri/medium/ru_RU-dmitri-medium.onnx.json",
    "sha256": "b7ed744f65ec73deb57fc8e419a5db5c0c5532026cf1cd21247f75937b6fbee2"
  },
  {
    "path": "piper/dmitri-MODEL_CARD",
    "url": "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/dmitri/medium/MODEL_CARD",
    "sha256": "4da875aca6642bd96f0327705e874cbbcc44bc1790ee1d08b3fc0eb266523e5d"
  }
]

FILTERED_SHA = "4d53f32b9e7d77fce73dad248ba8058e01c8acbf8aaf242149ee90bfe8a4ce60"

def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()

def verify(path, expected):
    if digest(path) != expected:
        raise ValueError("SHA-256 mismatch: "+path.name)

def download(url, target):
    if not url.startswith("https://"):
        raise ValueError("Only HTTPS public sources are allowed")
    with urllib.request.urlopen(url, timeout=60) as source, target.open("wb") as output:
        shutil.copyfileobj(source, output)

def relative_target(root, name):
    target = root/name
    if Path(name).is_absolute() or ".." in Path(name).parts or not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("Unsafe input path")
    return target

def fetch_inputs(destination, entries=None, filtered_sha=FILTERED_SHA, downloader=download):
    destination = Path(destination).resolve()
    if entries is None:
        entries = SOURCES
    names = [entry["path"] for entry in entries]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate input path")
    for entry in entries:
        cached = relative_target(destination, entry["path"])
        if cached.exists():
            verify(cached, entry["sha256"])
    filtered_name = "rureviews/rureviews-posneg-filtered.tsv"
    if (destination/filtered_name).exists():
        verify(destination/filtered_name, filtered_sha)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fetch-", dir=destination.parent) as folder:
        stage = Path(folder)
        for entry in entries:
            target = relative_target(stage, entry["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            cached = destination/entry["path"]
            if cached.is_file():
                shutil.copyfile(cached, target)
            else:
                downloader(entry["url"], target)
            verify(target, entry["sha256"])
        source = stage/"rureviews/source.csv"
        filtered = stage/filtered_name
        filtered.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(ROOT/"tools/pii_filter.py"), str(source), str(filtered), str(stage/"rureviews/pii-filter-report.txt")], check=True, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        verify(filtered, filtered_sha)
        for entry in entries:
            if entry.get("unpack"):
                archive = stage/entry["path"]
                with zipfile.ZipFile(archive) as bundle:
                    for member in bundle.infolist():
                        relative_target(archive.parent, member.filename)
                        if stat.S_ISLNK(member.external_attr >> 16):
                            raise ValueError("Archive symlinks are not allowed")
                    bundle.extractall(archive.parent)
        paths = sorted(p for p in stage.rglob("*") if p.is_file())
        (stage/"SHA256SUMS").write_text("".join(digest(p)+"  "+p.relative_to(stage).as_posix()+"\n" for p in paths))
        paths = sorted(p for p in stage.rglob("*") if p.is_file())
        for path in paths:
            target = destination/path.relative_to(stage)
            if target.exists():
                verify(target, digest(path))
        if not destination.exists():
            stage.rename(destination)
        else:
            for path in paths:
                target = destination/path.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    path.replace(target)
    return destination

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=INPUT)
    args = parser.parse_args()
    try:
        fetch_inputs(args.output)
    except (ValueError, OSError, subprocess.CalledProcessError, zipfile.BadZipFile) as error:
        parser.exit(1, "Input retrieval stopped: "+str(error)+"\n")
