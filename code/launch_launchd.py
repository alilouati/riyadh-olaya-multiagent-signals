"""Start the job runner as a macOS launchd agent, so it keeps running after Spyder is closed."""
import os, sys, subprocess, plistlib
R = "/Users/alilouati/Sumo/riyadh_agentic"
LABEL = "com.louati.riyadhrunner"
os.makedirs(R + "/logs", exist_ok=True)
pl = os.path.expanduser(f"~/Library/LaunchAgents/{LABEL}.plist")
os.makedirs(os.path.dirname(pl), exist_ok=True)
env = {k: os.environ[k] for k in ("HOME", "SUMO_HOME") if k in os.environ}
env["PATH"] = os.path.dirname(sys.executable) + ":/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
plistlib.dump({"Label": LABEL, "ProgramArguments": ["/usr/bin/caffeinate", "-ims", sys.executable, "-u", R + "/runner.py"],
               "WorkingDirectory": R, "RunAtLoad": True, "KeepAlive": True, "EnvironmentVariables": env,
               "StandardOutPath": R + "/logs/runner.out", "StandardErrorPath": R + "/logs/runner.out"}, open(pl, "wb"))
uid = os.getuid()
subprocess.run(["launchctl", "bootout", f"gui/{uid}/{LABEL}"], capture_output=True)
r = subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", pl], capture_output=True, text=True)
print("launchd agent started" if r.returncode == 0 else f"launchctl error {r.returncode}: {r.stderr}")
