"""One offline command, sequential jobs, resource gate, resumable clip checkpoints."""
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
from config import INPUT, PYTHON
BUDGET_SECONDS = 5400

def event(kind, **values):
    with (ROOT/"tests/run-journal.jsonl").open("a") as f:
        f.write(json.dumps(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(), kind=kind, **values))+"\n")

def checkpoint(status, reason=None):
    base = ROOT/"data/audio"
    journal = ROOT/"tests/run-journal.jsonl"
    rows = [json.loads(line) for line in journal.open()] if journal.exists() else []
    jobs = [row for row in rows if row["kind"] == "job_end"]
    peaks = {}
    for row in jobs:
        if row.get("peak_rss_bytes"):
            stage = row.get("stage", "unknown")
            peaks[stage] = max(peaks.get(stage, 0), row["peak_rss_bytes"])
    record = {"status": status, "reason": reason, "time": datetime.datetime.now(datetime.timezone.utc).isoformat(), "synthesized": len(list(base.glob("*.synth.json"))), "encoded": len(list(base.glob("*.encoded.json"))), "recognized": sum(len(p.stem) == 64 for p in base.glob("*.json")), "compute_seconds": sum(row["seconds"] for row in jobs), "peak_rss_bytes_by_stage": peaks, "test_started": (ROOT/"results/test-started.json").exists(), "test_complete": (ROOT/"results/final-evaluation.json").exists(), "time_l": "unavailable in sandbox; approved resource.getrusage replacement"}
    target = ROOT/"results/progress.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2)+"\n")
    temp.replace(target)
    return record

def gate(stage):
    bootstrap = {"synth": 650_000_000, "encode": 200_000_000, "asr": 650_000_000, "classify": 1_000_000_000, "calibrate": 1_000_000_000, "verify": 250_000_000}[stage]
    journal = ROOT/"tests/run-journal.jsonl"
    previous = [r["peak_rss_bytes"] for r in map(json.loads, journal.open()) if r["kind"] == "job_end" and r.get("stage") == stage and r.get("peak_rss_bytes")] if journal.exists() else []
    expected_peak = max(previous)*1.15 if previous else bootstrap
    multiplier = 1.5 if stage in {"calibrate", "classify"} else 2.
    if stage == "classify":
        calibration = json.loads((ROOT/"results/training-calibration.json").read_text())
        calibration_peaks = [r["peak_rss_bytes"] for r in map(json.loads, journal.open()) if r["kind"] == "job_end" and r.get("stage") == "calibrate" and r.get("peak_rss_bytes")]
        measured_peak = max([calibration["self_peak_rss_bytes"], *calibration_peaks])
        expected_peak = max(measured_peak*calibration["full_texts_upper_bound"]/calibration["sample_texts"], max(previous, default=0))
    required = multiplier*expected_peak
    for waits in range(4):
        info = json.loads(subprocess.run(["bb", "ballast", "status", "--json"], check=True, capture_output=True, text=True).stdout)
        sample = info["sample"]
        ratio = sample["headroomBytes"]/sample["totalBytes"]
        event("memory", stage=stage, wait=waits, ratio=ratio, expected_peak_bytes=expected_peak, required_headroom_bytes=required, sample=sample)
        if sample["headroomBytes"] >= required:
            return
        if waits == 3:
            event("resource_stop", stage=stage, reason=f"headroom below {multiplier} times scaled stage peak after three five-minute waits")
            raise SystemExit(75)
        print(f"Memory gate closed for {stage}: insufficient stage reserve; waiting 5 minutes ({waits+1}/3)", flush=True)
        for _ in range(30):
            time.sleep(10)

def used_compute():
    path = ROOT/"tests/run-journal.jsonl"
    if not path.exists():
        return 0
    return sum(row.get("seconds", 0) for row in map(json.loads, path.open()) if row["kind"] == "job_end")

def job(script, *arguments):
    stage = arguments[0] if script == "audio.py" else "classify" if script == "classify.py" else "calibrate" if script == "calibrate.py" else "verify"
    gate(stage)
    used = used_compute()
    if used >= BUDGET_SECONDS:
        event("budget_stop", seconds=used)
        raise SystemExit(76)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    name = script.replace("/", "_")+"-"+("-".join(arguments) or "run")
    index = len(list((ROOT/"tests").glob("timing-*.txt")))
    timing = ROOT/"tests"/f"timing-{index:04d}-{name}.txt"
    telemetry = timing.with_suffix(".json")
    started = time.monotonic()
    event("job_start", script=script, arguments=arguments)
    with timing.open("w") as output:
        process = subprocess.Popen([PYTHON, str(ROOT/"measure.py"), str(telemetry), str(ROOT/script), *arguments], cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        while process.poll() is None:
            if used + time.monotonic()-started > BUDGET_SECONDS:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait()
                event("job_end", stage=stage, seconds=time.monotonic()-started, exit=process.returncode, timing=str(timing.relative_to(ROOT)))
                event("budget_stop", reason="compute limit reached; active batch stopped, committed clips retained")
                raise SystemExit(76)
            time.sleep(1)
    seconds = time.monotonic()-started
    output = timing.read_text()
    stats = json.loads(telemetry.read_text()) if telemetry.exists() else {}
    rss = stats.get("conservative_peak_rss_bytes")
    event("job_end", stage=stage, seconds=seconds, exit=process.returncode, peak_rss_bytes=rss, measurement=stats, timing=str(timing.relative_to(ROOT)))
    after = json.loads(subprocess.run(["bb", "ballast", "status", "--json"], check=True, capture_output=True, text=True).stdout)
    event("memory_after", stage=stage, sample=after["sample"])
    checkpoint("running")
    if rss is None or rss > 1_200_000_000 or process.returncode:
        print(output[-4000:], flush=True)
        raise SystemExit(process.returncode or 77)
    return timing

def pending(stage):
    from audio import load_lines, pending_clips
    return len(pending_clips(load_lines(ROOT/"data/audio-selection.jsonl"), ROOT/"data/audio", stage))

def main():
    for directory in ("data", "results", "tests"):
        (ROOT/directory).mkdir(exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    lock = ROOT/"tests/run.lock"
    try:
        handle = lock.open("x")
    except FileExistsError:
        raise SystemExit("Another run may be active. Inspect run.lock; do not run concurrently.")
    with handle:
        handle.write(str(os.getpid()))
    try:
        subprocess.run(["shasum", "-a", "256", "-c", "SHA256SUMS"], cwd=INPUT, check=True)
        if not (ROOT/"data/audio-selection.jsonl").exists():
            subprocess.run([PYTHON, str(ROOT/"prepare.py")], cwd=ROOT, check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            evidence = INPUT/"review/determinism-before.sha256"
            review = INPUT/"review/pii-manual-review.md"
            if not (evidence.exists() and review.exists()):
                raise SystemExit("Review the generated 200-text PII sample before rerunning.")
            subprocess.run(["shasum", "-a", "256", "-c", str(evidence)], cwd=ROOT, check=True)
            event("pii_review_reused", reason="identical split, audio selection and reviewed 200-text sample SHA")
        if args.pilot:
            job("audio.py", "synth", "--limit", "5")
            return
        for stage in ("synth", "encode", "asr"):
            while left := pending(stage):
                print(stage, "remaining", left, flush=True)
                job("audio.py", stage, "--limit", "50")
        subprocess.run([PYTHON, str(ROOT/"audio.py"), "manifest"], cwd=ROOT, check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        job("tools/audit_audio.py")
        if not (ROOT/"results/final-evaluation.json").exists():
            if (ROOT/"results/test-started.json").exists():
                raise SystemExit("Test was already started; refusing a second evaluation. Inspect saved predictions.")
            if not (ROOT/"results/training-calibration.json").exists():
                job("calibrate.py")
            job("classify.py")
        job("tools/test_resume.py")
        verification = job("tools/test_contract.py")
        (ROOT/"tests/green.txt").write_text(verification.read_text())
        corruption = job("tools/control.py")
        (ROOT/"tests/control.txt").write_text(corruption.read_text())
        job("tools/recount_predictions.py")
        subprocess.run([PYTHON, str(ROOT/"summarize.py")], cwd=ROOT, check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        final_status = json.loads((ROOT/"results.json").read_text())["status"]
        checkpoint(final_status)
    except BaseException as error:
        checkpoint("stopped", reason=f"{type(error).__name__}: {error}")
        raise
    finally:
        lock.unlink()

if __name__ == "__main__":
    main()
