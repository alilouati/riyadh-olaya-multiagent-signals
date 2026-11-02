"""Zip all version-2 outputs and the trained policies into outputs_v2/results_v2.zip."""
import os, zipfile
R = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(R, "outputs_v2")
with zipfile.ZipFile(os.path.join(O, "results_v2.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    if os.path.exists(os.path.join(O, "summary.csv")): z.write(os.path.join(O, "summary.csv"), "summary.csv")
    for d in sorted(os.listdir(os.path.join(O, "runs"))):
        for f in os.listdir(os.path.join(O, "runs", d)):
            if f != "snap.jsonl": z.write(os.path.join(O, "runs", d, f), f"runs/{d}/{f}")
    P = os.path.join(R, "policies")
    for f in os.listdir(P): z.write(os.path.join(P, f), f"policies/{f}")
    L = os.path.join(R, "logs")
    for f in os.listdir(L):
        if f.startswith("rl_train") or f.startswith("env_probe"): z.write(os.path.join(L, f), f"logs/{f}")
print("ok")
