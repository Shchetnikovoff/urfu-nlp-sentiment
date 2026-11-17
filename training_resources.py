"""Approved 1 GB hard cap for this task's own training processes."""
import json
import os
from pathlib import Path
import resource
import threading
import time

ROOT = Path(__file__).resolve().parent
LIMIT = 1_000_000_000

def snapshot():
    return {"self_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "children_peak_rss_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}

def start_monitor(stage):
    def monitor():
        while True:
            stats = snapshot()
            if stats["self_peak_rss_bytes"] > LIMIT:
                record = dict(stats, stage=stage, hard_cap_bytes=LIMIT, reason="training hard cap exceeded; completed artifacts retained")
                target = ROOT/"results/training-memory-stop.json"
                temp = target.with_suffix(".tmp")
                temp.write_text(json.dumps(record)+"\n")
                temp.replace(target)
                telemetry = os.environ.get("UCH27_TELEMETRY_PATH")
                if telemetry:
                    Path(telemetry).write_text(json.dumps(dict(record, success=False, conservative_peak_rss_bytes=stats["self_peak_rss_bytes"]+stats["children_peak_rss_bytes"], measurement="resource.getrusage hard-cap stop"))+"\n")
                os._exit(78)
            time.sleep(.05)
    threading.Thread(target=monitor, daemon=True).start()

def check_training_peak():
    stats = snapshot()
    assert stats["self_peak_rss_bytes"] <= LIMIT, stats
    return stats
