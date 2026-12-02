"""Appends this Mac's sleep intervals for a day to results/sleep_intervals.json, so analyze.py can take them out of
wall time. Run it before the power log rotates:  python3 sleep_log.py 2026-12-02"""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

day = sys.argv[1]
out = Path(__file__).resolve().parent / "results" / "sleep_intervals.json"
log = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True).stdout.splitlines()
intervals, start = [], None
for line in log:
    if not line.startswith(day):
        continue
    when = datetime.strptime(line[:25], "%Y-%m-%d %H:%M:%S %z").astimezone(timezone.utc)
    kind = line[26:46].strip()
    if kind == "Sleep" and start is None:
        start = when
    elif kind == "Wake" and start is not None:  # DarkWake keeps the machine asleep for user processes
        intervals.append([start.isoformat(), when.isoformat()])
        start = None
old = json.loads(out.read_text()) if out.exists() else []
merged = sorted({tuple(i) for i in old + intervals})
out.write_text(json.dumps([list(i) for i in merged], indent=1) + "\n")
print(json.dumps(merged, indent=1))
