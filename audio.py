"""Offline, checkpointed audio stages. Run only through run.py resource gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import wave

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parent
from config import INPUT
from config import FFMPEG

def save(path, obj):
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n")
    temp.replace(path)

def load_lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def check_peak():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert peak <= 1_200_000_000, f"RSS budget exceeded: {peak}"
    return {"self_peak_rss_bytes": peak, "children_peak_rss_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}

def pending_clips(selection, base, stage):
    suffix = {"synth": ".synth.json", "encode": ".encoded.json", "asr": ".json"}[stage]
    return [row for row in selection if not (base/(row["id"]+suffix)).is_file()]

def audio_batch(stage, limit):
    base = ROOT/"data/audio"
    base.mkdir(exist_ok=True)
    selection = load_lines(ROOT/"data/audio-selection.jsonl")
    pending = pending_clips(selection, base, stage)[:limit]
    if not pending:
        return
    if stage == "synth":
        import numpy as np
        import onnxruntime as ort
        import soundfile as sf
        from scipy.signal import resample_poly
        from piper.voice import PiperVoice
        from piper.config import PiperConfig, SynthesisConfig
        voice = None
        loaded = None
        for row in pending:
            prefix = base/row["id"]
            if loaded != row["voice"]:
                voice = None
                model_path = INPUT/"piper"/f'{row["voice"]}-ru_RU-{row["voice"]}-medium.onnx'
                options = ort.SessionOptions()
                options.intra_op_num_threads = options.inter_op_num_threads = 1
                voice = PiperVoice(session=ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"]), config=PiperConfig.from_dict(json.loads(Path(str(model_path)+".json").read_text())), download_dir=base)
                loaded = row["voice"]
            chunks = list(voice.synthesize(row["text"], syn_config=SynthesisConfig(noise_scale=0, noise_w_scale=0, normalize_audio=False)))
            assert chunks, row["id"]
            rate = chunks[0].sample_rate
            signal = np.concatenate([chunk.audio_float_array for chunk in chunks]).astype(np.float32)
            from math import gcd
            divisor = gcd(rate, 48000)
            clean = resample_poly(signal, 48000//divisor, rate//divisor).astype(np.float32)
            peak = float(np.max(np.abs(clean)))
            assert peak > 0 and np.isfinite(clean).all()
            clean *= .9/peak
            mixed = clean.copy()
            measured = None
            if row["noisy"]:
                rng = np.random.default_rng(1727 + int(row["id"][:8], 16))
                noise = rng.standard_normal(len(clean)).astype(np.float32)
                noise *= np.sqrt(np.mean(clean**2)/np.mean(noise**2)/10**(row["target_snr_db"]/10))
                mixed += noise
                measured = float(10*np.log10(np.sum(clean**2)/np.sum(noise**2)))
            gain = min(1., .9/float(np.max(np.abs(mixed))))
            clean *= gain
            mixed *= gain
            clean_path = prefix.with_suffix(".clean.wav")
            mixed_path = prefix.with_suffix(".input.wav")
            sf.write(clean_path, clean, 48000, subtype="FLOAT")
            sf.write(mixed_path, mixed, 48000, subtype="FLOAT")
            record = dict(row, measured_snr_db=measured, snr_measurement="before codec; saved clean and mixed PCM float", peak_normalization=.9, post_noise_gain=gain, source_sample_rate=rate, transport_sample_rate=48000, asr_sample_rate=16000, codec="opus", channels=1)
            for key, path in (("clean_wav", clean_path), ("input_wav", mixed_path)):
                record[key] = str(path.relative_to(ROOT))
                record[key+"_sha256"] = sha(path)
            record.setdefault("resource_peaks", {})["synth"] = check_peak()
            save(prefix.with_suffix(".synth.json"), record)
            print("synth", row["id"], flush=True)
    elif stage == "encode":
        for row in pending:
            prefix = base/row["id"]
            record = json.loads(prefix.with_suffix(".synth.json").read_text())
            mixed_path = ROOT/record["input_wav"]
            assert sha(mixed_path) == record["input_wav_sha256"]
            ogg_path, wav_path = prefix.with_suffix(".ogg"), prefix.with_suffix(".wav")
            subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-y", "-threads", "1", "-i", str(mixed_path), "-ac", "1", "-ar", "48000", "-c:a", "libopus", "-b:a", "24k", str(ogg_path)], check=True)
            subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-y", "-threads", "1", "-i", str(ogg_path), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path)], check=True)
            with wave.open(str(wav_path), "rb") as stream:
                record["duration_seconds"] = stream.getnframes()/16000
            for key, path in (("ogg", ogg_path), ("wav", wav_path)):
                record[key] = str(path.relative_to(ROOT))
                record[key+"_sha256"] = sha(path)
            record.setdefault("resource_peaks", {})["encode"] = check_peak()
            save(prefix.with_suffix(".encoded.json"), record)
            print("encode", row["id"], flush=True)
    else:
        from vosk import Model, KaldiRecognizer, SetLogLevel
        SetLogLevel(-1)
        model = Model(str(INPUT/"vosk/vosk-model-small-ru-0.22"))
        for row in pending:
            prefix = base/row["id"]
            record = json.loads(prefix.with_suffix(".encoded.json").read_text())
            assert sha(ROOT/record["wav"]) == record["wav_sha256"]
            recognizer = KaldiRecognizer(model, 16000)
            pieces = []
            with wave.open(str(ROOT/record["wav"]), "rb") as audio:
                while block := audio.readframes(4000):
                    if recognizer.AcceptWaveform(block):
                        pieces.append(json.loads(recognizer.Result()).get("text", ""))
            pieces.append(json.loads(recognizer.FinalResult()).get("text", ""))
            record["transcript"] = " ".join(piece for piece in pieces if piece).strip()
            record.setdefault("resource_peaks", {})["asr"] = check_peak()
            save(prefix.with_suffix(".json"), record)
            print("asr", row["id"], flush=True)

def manifest():
    rows = []
    for row in load_lines(ROOT/"data/audio-selection.jsonl"):
        path = ROOT/"data/audio"/(row["id"]+".json")
        assert path.is_file(), f"ASR incomplete: {row['id']}"
        rows.append(json.loads(path.read_text()))
    target = ROOT/"data/audio-manifest.jsonl"
    temp = target.with_suffix(".tmp")
    with temp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
    temp.replace(target)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["synth", "encode", "asr", "manifest"])
    parser.add_argument("--limit", type=int, default=25)
    args = parser.parse_args()
    if args.stage == "manifest":
        manifest()
    else:
        audio_batch(args.stage, args.limit)
