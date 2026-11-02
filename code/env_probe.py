"""Report the Python packages and Ollama version available to the job runner."""
import sys, importlib, json, urllib.request, subprocess, os, platform
out = {"python": sys.version, "exe": sys.executable, "platform": platform.platform()}
for m in ("torch", "numpy", "pandas", "gymnasium", "stable_baselines3", "sumolib", "traci"):
    try:
        mod = importlib.import_module(m); out[m] = getattr(mod, "__version__", "ok")
    except Exception as e: out[m] = "MISSING " + str(e)[:60]
try: out["ollama"] = json.loads(urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=5).read())
except Exception as e: out["ollama"] = "ERR " + str(e)
try: out["ollama_models"] = [m["name"] for m in json.loads(urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5).read())["models"]]
except Exception as e: out["ollama_models"] = "ERR " + str(e)
try: out["pip_ok"] = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True, text=True).stdout.strip()
except Exception as e: out["pip_ok"] = str(e)
R = os.path.dirname(os.path.abspath(__file__))
json.dump(out, open(os.path.join(R, "logs", "env_probe.json"), "w"), indent=1)
