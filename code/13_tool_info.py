"""Record the software stack used in the experiments: SUMO, Ollama, model, Python packages, machine."""
import os, sys, json, subprocess, platform, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
home, b = find_sumo()
def run(c):
    try: return subprocess.run(c, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e: return f"ERR {e}"
info = {"sumo": run([b("sumo"), "--version"]).splitlines()[:2], "platform": platform.platform(), "machine": platform.machine(),
        "python": sys.version.split()[0], "ollama_version": run(["ollama", "--version"]) or run(["/usr/local/bin/ollama", "--version"]) or run(["/opt/homebrew/bin/ollama", "--version"])}
for ep in ("api/version", "api/tags", "api/ps"):
    try: info[ep] = json.loads(urllib.request.urlopen(f"http://localhost:11434/{ep}", timeout=20).read())
    except Exception as e: info[ep] = f"ERR {e}"
try:
    req = urllib.request.Request("http://localhost:11434/api/show", data=json.dumps({"model": "llama3.2:latest"}).encode(), headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=30).read()); d.pop("license", None); d.pop("modelfile", None); d.pop("template", None)
    info["show_llama3.2"] = d
except Exception as e: info["show_llama3.2"] = f"ERR {e}"
for m in ("traci", "sumolib", "numpy", "pandas", "torch"):
    try: info[m] = __import__(m).__version__ if hasattr(__import__(m), "__version__") else "present"
    except Exception as e: info[m] = f"absent"
info["hw"] = run(["sysctl", "-n", "machdep.cpu.brand_string"]) or run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"])
info["mem"] = run(["/usr/sbin/sysctl", "-n", "hw.memsize"])
json.dump(info, open(os.path.join(OUT, "tool_info.json"), "w"), indent=1, default=str)
print(json.dumps(info, indent=1, default=str)[:3000])
