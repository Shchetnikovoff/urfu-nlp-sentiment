"""Read saved waveforms and independently verify SNR, checksums, and amplitude."""
import json
from pathlib import Path
import sys
import wave
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audio import load_lines, sha
rows = load_lines(ROOT/"data/audio-manifest.jsonl")
snr_values = []
sample_count = clipped_samples = 0
square_sum = 0.
for row in rows:
    for field in ("clean_wav", "input_wav", "ogg", "wav"):
        assert sha(ROOT/row[field]) == row[field+"_sha256"], (row["id"], field)
    clean, clean_rate = sf.read(ROOT/row["clean_wav"], dtype="float32")
    mixed, mixed_rate = sf.read(ROOT/row["input_wav"], dtype="float32")
    assert clean_rate == mixed_rate == 48000
    assert clean.ndim == mixed.ndim == 1 and clean.shape == mixed.shape
    assert np.isfinite(clean).all() and np.isfinite(mixed).all()
    assert float(np.max(np.abs(clean))) <= .90001 and float(np.max(np.abs(mixed))) <= .90001
    if row["noisy"]:
        snr = float(10*np.log10(np.sum(clean.astype(np.float64)**2)/np.sum((mixed.astype(np.float64)-clean)**2)))
        assert abs(snr-row["target_snr_db"]) < .01
        snr_values.append(snr)
    else:
        assert np.array_equal(clean, mixed)
    with wave.open(str(ROOT/row["wav"]), "rb") as stream:
        assert (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) == (16000, 1, 2)
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        assert abs(len(pcm)/16000-row["duration_seconds"]) < 1e-8
    clipped_samples += int(np.count_nonzero(np.abs(pcm.astype(np.int32)) >= 32767))
    square_sum += float(np.sum((pcm.astype(np.float64)/32768)**2))
    sample_count += len(pcm)
result = {"clips": len(rows), "verified_sha_files": len(rows)*4, "noisy_clips": len(snr_values), "snr_min_db": min(snr_values), "snr_max_db": max(snr_values), "decoded_sample_rms": (square_sum/sample_count)**.5, "decoded_clipped_samples": clipped_samples, "decoded_sample_count": sample_count, "pass": True}
(ROOT/"tests/audio-audit.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result))
