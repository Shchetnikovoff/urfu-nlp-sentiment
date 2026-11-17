"""Portable locations only; scientific processing remains unchanged."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
INPUT = Path(os.environ.get("NLP_HW3_DATA", ROOT/"inputs")).expanduser().resolve()
PYTHON = sys.executable
FFMPEG = os.environ.get("NLP_HW3_FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("NLP_HW3_FFPROBE", "ffprobe")
