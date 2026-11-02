"""Shared settings: Riyadh Olaya multi-junction agentic signal-control study."""
import os, sys, shutil, json
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
SIM = os.path.join(ROOT, "sim")
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(ROOT, "figures")
for d in (SIM, OUT, FIG):
    os.makedirs(d, exist_ok=True)

LLM_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:7b")

YELLOW_S, ALL_RED_S = 3, 2
MIN_GREEN_S, MAX_GREEN_S, MAX_RED_S = 8, 60, 120
EV_SHARE = 0.25
WARMUP_S = 600
DEMAND_S = 3600
CLEAR_S = 900


def find_sumo():
    cands = [os.environ.get("SUMO_HOME", ""),
             "/Library/Frameworks/EclipseSUMO.framework/Versions/Current/EclipseSUMO/share/sumo",
             "/opt/homebrew/opt/sumo/share/sumo", "/usr/share/sumo"]
    home = next((c for c in cands if c and os.path.isdir(os.path.join(c, "tools"))), None)
    if home is None:
        sys.exit("SUMO not found")
    os.environ["SUMO_HOME"] = home
    t = os.path.join(home, "tools")
    if t not in sys.path:
        sys.path.append(t)

    def b(n):
        for p in (os.path.join(home, "bin", n), os.path.join(home, "..", "..", "bin", n), shutil.which(n)):
            if p and os.path.isfile(p):
                return os.path.abspath(p)
        return n
    return home, b


def jdump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
