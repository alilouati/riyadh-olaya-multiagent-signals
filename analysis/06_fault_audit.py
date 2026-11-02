"""Fault containment: of injected faulty proposals, how many the verifier rejected, how many passed, and how many were executed
(twin accepted the collective plan set in that epoch; or no twin)."""
import os, sys, json, glob, collections
OUT = sys.argv[1]
R = collections.defaultdict(lambda: collections.Counter())
for d in sorted(glob.glob(os.path.join(OUT, "runs", "*_f*0.3"))):
    rid = os.path.basename(d); kind = "harmful" if "harmful" in rid else "halluc"; ctrl = rid.split("_s")[0].split("_", 1)[1]
    recs = []
    for l in open(os.path.join(d, "decisions.jsonl")):
        try: recs.append(json.loads(l))
        except Exception: pass
    twin = {r["t"]: bool(r.get("accepted")) for r in recs if r["agent"] == "twin"}
    key = (kind, ctrl); R[key]["runs"] += 0
    for r in recs:
        if r["agent"] in ("twin", "coordinator"): continue
        if "injected fault" not in r.get("reply", ""): continue
        R[key]["injected"] += 1
        if not r["accepted"]: R[key]["rejected_verifier"] += 1; continue
        R[key]["passed_verifier"] += 1
        ex = twin.get(r["t"], True)
        R[key]["executed"] += ex
    R[key]["runs"] += 1
out = {f"{k[0]}|{k[1]}": dict(v) for k, v in R.items()}
json.dump(out, open(os.path.join(OUT, "fault_audit.json"), "w"), indent=1)
for k, v in out.items(): print(k, v, "executed %.0f%%" % (100 * v.get("executed", 0) / max(1, v.get("injected", 1))))
