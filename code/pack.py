"""Zip all run outputs (summary, timeseries, decision logs, snapshots) and summary.csv into outputs/results_pack.zip."""
import os, zipfile
R = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(R, "outputs")
with zipfile.ZipFile(os.path.join(O, "results_pack.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("summary.csv", "calibration.csv", "network_summary.json"):
        if os.path.exists(os.path.join(O, f)): z.write(os.path.join(O, f), f)
    for d in sorted(os.listdir(os.path.join(O, "runs"))):
        if d.endswith("_gui"): continue
        for f in os.listdir(os.path.join(O, "runs", d)):
            z.write(os.path.join(O, "runs", d, f), f"runs/{d}/{f}")
print("ok")
