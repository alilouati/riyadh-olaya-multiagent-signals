"""Calibrate the demand scale so that the evening-peak travel-time index (travel time / free-flow time) under the
fixed-time plans matches the TomTom Traffic Index 2025 for Riyadh's evening rush (90.4 % extra time -> TTI 1.90).
Runs 02_demand + 03_run (fixed) for several scales, interpolates, writes outputs/calibration.json."""
import os, sys, json, subprocess, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
TARGET = 1.904
scales = [float(x) for x in sys.argv[1:]] or [0.6, 0.8, 1.0, 1.2]
res = []
for s in scales:
    subprocess.run([sys.executable, os.path.join(ROOT, "02_demand.py"), f"{s:g}", "1", "peak"], check=True)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "03_run.py"), "peak", "fixed", "1", f"{s:g}"], capture_output=True, text=True, env=dict(os.environ, CALIB="1"))
    S = json.loads(r.stdout.strip().splitlines()[-1])
    res.append((s, S["tti"], S["mean_delay_s"], S["unfinished"], S["finished"]))
    print("scale", s, "TTI", S["tti"], "delay", S["mean_delay_s"], "unfinished", S["unfinished"], flush=True)
res.sort()
best = None
for (s0, t0, *_), (s1, t1, *_) in zip(res[:-1], res[1:]):
    if (t0 - TARGET) * (t1 - TARGET) <= 0 and t1 != t0:
        best = s0 + (TARGET - t0) * (s1 - s0) / (t1 - t0)
if best is None:
    best = min(res, key=lambda r: abs(r[1] - TARGET))[0]
json.dump({"scale": round(best, 3), "target_tti": TARGET, "points": res}, open(os.path.join(OUT, "calibration.json"), "w"), indent=1)
print("calibrated scale", best)
