"""Background job queue for the Olaya agentic study.
Reads jobs/queue.txt (one job per line: '<script.py> <args...>'), runs up to WORKERS jobs at a time,
writes logs/<job>.log and logs/done/<job>.done; re-reads the queue every 20 s so jobs can be appended.
Stops when the file jobs/STOP exists or after MAX_HOURS."""
import os, sys, time, subprocess, hashlib, json, signal
signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGHUP, signal.SIG_IGN)
ROOT = os.path.dirname(os.path.abspath(__file__))
Q = os.path.join(ROOT, "jobs", "queue.txt"); LOG = os.path.join(ROOT, "logs"); DONE = os.path.join(LOG, "done")
os.makedirs(DONE, exist_ok=True)
def workers():                      # re-read every loop so parallelism can be changed without a restart
    try: return max(1, int(open(os.path.join(ROOT, "jobs", "workers.txt")).read().strip()))
    except Exception: return 1
MAX_HOURS = float(os.environ.get("MAX_HOURS", "5000"))
t0 = time.time(); running = {}
def name(line): return line.replace(".py", "").replace(" ", "_").replace("/", "-")[:120]
while time.time() - t0 < MAX_HOURS * 3600 and not os.path.exists(os.path.join(ROOT, "jobs", "STOP4")):
    for k, (p, fh, ts) in list(running.items()):
        if p.poll() is not None:
            fh.close(); open(os.path.join(DONE, k + ".done"), "w").write(f"rc={p.returncode} wall={time.time()-ts:.0f}\n"); del running[k]
    lines = [l.strip() for l in open(Q).read().splitlines() if l.strip() and not l.startswith("#")] if os.path.exists(Q) else []
    def busy(k):                     # a job left running by an earlier runner keeps writing its log
        p = os.path.join(LOG, k + ".log"); return os.path.exists(p) and time.time() - os.path.getmtime(p) < 180
    pend = [l for l in lines if name(l) not in running and not os.path.exists(os.path.join(DONE, name(l) + ".done")) and not busy(name(l))]
    while pend and len(running) < workers():
        l = pend.pop(0); k = name(l); parts = l.split()
        fh = open(os.path.join(LOG, k + ".log"), "w")
        env = dict(os.environ); 
        for kv in [x for x in parts if "=" in x and not x.endswith(".py")]:
            a, v = kv.split("=", 1); env[a] = v
        args = [x for x in parts if "=" not in x or x.endswith(".py")]
        running[k] = (subprocess.Popen([sys.executable, os.path.join(ROOT, args[0])] + args[1:], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True), fh, time.time())
    json.dump({"t": time.strftime("%H:%M:%S"), "running": list(running), "pending": len(pend)}, open(os.path.join(LOG, "runner_status.json"), "w"))
    time.sleep(20)
