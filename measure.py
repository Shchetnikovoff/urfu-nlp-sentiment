"""Measure this Python process without querying restricted kernel clock counters."""
import json
import os
from pathlib import Path
import resource
import runpy
import sys
import time

target = Path(sys.argv[1])
os.environ["UCH27_TELEMETRY_PATH"] = str(target)
script = sys.argv[2]
arguments = sys.argv[3:]
sys.argv = [script, *arguments]
started = time.monotonic()
success = False
try:
    runpy.run_path(script, run_name="__main__")
    success = True
except SystemExit as error:
    success = error.code in (None, 0)
    raise
finally:
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    report = {"pid": os.getpid(), "success": success, "seconds": time.monotonic()-started, "self_peak_rss_bytes": own.ru_maxrss, "children_peak_rss_bytes": children.ru_maxrss, "conservative_peak_rss_bytes": own.ru_maxrss+children.ru_maxrss, "measurement": "resource.getrusage, macOS bytes; time -l unavailable"}
    target.write_text(json.dumps(report, indent=2)+"\n")
    print("RESOURCE "+json.dumps(report), flush=True)
