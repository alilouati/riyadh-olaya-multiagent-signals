"""Run one experiment (version 2: schema-constrained agents, MARL baselines, twin selection, fault injection,
delay accounting that includes vehicles still in the network and insertion delay).
Usage: 03_run.py <scenario> <controller> <seed> [scale]
 scenario: peak | incident | metro | emergency
 controller: fixed | actuated | maxpressure | llm_naive | agentic | agentic_notwin | agentic_noverify |
             agentic_nocoord | agentic_nomemory
Outputs: outputs/runs/<scenario>_<controller>_s<seed>/{summary.json, decisions.jsonl, timeseries.csv}
and one line appended to outputs/summary.csv."""
import os, sys, json, time, csv, math, tempfile, xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
home, b = find_sumo()
import traci, sumolib
if os.environ.get("DEMO"):  # closing the sumo-gui window ends a demo; say so instead of printing a traceback
    _hook = sys.excepthook
    sys.excepthook = lambda t, v, tb: print("sumo-gui was closed, demo stopped.") if issubclass(t, traci.exceptions.FatalTraCIError) else _hook(t, v, tb)
from sim_core import Junction, ActJunction
import agents as A
import agents_v2 as A2
import rl_core as RL
import random as _random
OUT = os.environ.get("OUT_DIR", os.path.join(ROOT, "outputs_v2")); os.makedirs(OUT, exist_ok=True)

scen, ctrl, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
scale = float(sys.argv[4]) if len(sys.argv) > 4 else float(json.load(open(os.path.join(OUT, "calibration.json")))["scale"]) \
    if os.path.exists(os.path.join(OUT, "calibration.json")) else 1.0
JUNCTION_MODEL = os.environ.get("JUNCTION_MODEL", "llama3.2:latest")
COORD_MODEL = os.environ.get("COORD_MODEL", "llama3.2:latest")
EPOCH = 120            # agent decision epoch (s)
HEARTBEAT = 360        # an untriggered junction agent is still consulted at least this often (agentic)
END = DEMAND_S + CLEAR_S

FAULT = float(os.environ.get("FAULT", "0")); FAULT_KIND = os.environ.get("FAULT_KIND", "harmful")
MODEL_TAG = "" if JUNCTION_MODEL.startswith("llama3.2") else "_" + JUNCTION_MODEL.replace(":", "").replace(".", "")
rid = f"{scen}_{ctrl}_s{seed}_x{scale:g}" + (f"_f{FAULT_KIND}{FAULT:g}" if FAULT > 0 else "") + MODEL_TAG + ("_gui" if os.environ.get("GUI") or os.environ.get("DEMO") else "")
RD = os.path.join(OUT, "runs", rid); os.makedirs(RD, exist_ok=True)
tmp = tempfile.mkdtemp(prefix="olaya_")
rou = os.path.join(SIM, "routes", f"{'peak' if scen == 'incident' else scen}_s{seed}_x{scale:g}.rou.xml")
if not os.path.exists(rou):
    import subprocess
    subprocess.run([sys.executable, os.path.join(ROOT, "02_demand.py"), str(scale), str(seed), "peak" if scen == "incident" else scen], check=True)
ON_ACT = ctrl == "actuated" or ctrl.startswith("llm") or ctrl.startswith("agentic") or ctrl == "rule_twin" or ctrl.startswith("marl")
net_file = os.path.join(SIM, "olaya_actuated.net.xml" if ON_ACT else "olaya_delaybased.net.xml" if ctrl == "delaybased" else "olaya.net.xml")
base = [b("sumo"), "-n", net_file, "-r", rou, "-a", os.path.join(SIM, "bus.add.xml"), "--seed", str(seed),
        "--time-to-teleport", "300", "--ignore-route-errors", "--no-step-log", "--no-warnings",
        "--waiting-time-memory", "900", "--device.rerouting.probability", "0.3", "--device.rerouting.period", "120",
        "--end", str(END)]
trip = os.path.join(tmp, "tripinfo.xml")
cmd = base + ["--tripinfo-output", trip, "--tripinfo-output.write-unfinished", "--device.emissions.probability", "1"]
DEMO = os.environ.get("DEMO")            # watch a run live in sumo-gui (no screenshots, window stays open)
GUI = os.environ.get("GUI") or DEMO
FR_DIR = os.path.join(OUT, "video_frames", rid)
if GUI:
    if not DEMO:
        os.makedirs(FR_DIR, exist_ok=True)
    cmd = [b("sumo-gui")] + cmd[1:] + ["--start", "--delay", os.environ.get("DEMO_DELAY", "40") if DEMO else "0",
                                       "--window-size", "1280,800"] + ([] if DEMO else ["--quit-on-end"])
    vs = os.path.join(SIM, "view.xml")
    open(vs, "w").write('<viewsettings><scheme name="standard"/><delay value="0"/></viewsettings>')
    cmd += ["-g", vs]
traci.start(cmd, label="main")
tc = traci.getConnection("main")
net = sumolib.net.readNet(net_file)

tmap = json.load(open(os.path.join(SIM, "tls_map.json")))
names = {}
for m in tmap:
    if m["tls"]:
        names.setdefault(m["tls"], f'{m["main"]} x {m["cross"]}')
tls_ids = [t for t in names if t in tc.trafficlight.getIDList()]
if GUI:
    gx, gy = net.convertLonLat2XY(float(os.environ.get("GUI_LON", "46.6820")), float(os.environ.get("GUI_LAT", "24.7000")))
    tc.gui.setOffset("View #0", gx, gy); tc.gui.setZoom("View #0", float(os.environ.get("GUI_ZOOM", "600")))
    GUI_T0, GUI_T1, GUI_DT = (int(x) for x in os.environ.get("GUI_T", f"0,{END},5" if DEMO else "1440,2640,6").split(","))
adaptive = ctrl not in ("fixed", "actuated", "delaybased")
JC = ActJunction if ON_ACT else Junction
J = {t: JC(tc, t, names[t], net) for t in tls_ids} if adaptive else {}

rule = ctrl == "rule_twin"                 # same pipeline, LLM replaced by a queue-proportional rule
use_llm = ctrl.startswith("llm") or ctrl.startswith("agentic") or rule
agentic = ctrl.startswith("agentic") or rule
use_twin = agentic and ctrl != "agentic_notwin"
twin_select = ctrl == "agentic_twinsel"       # twin chooses among keep / LLM plans / rule plans over a 300-s horizon
use_schema = ctrl != "agentic_noschema"
marl = ctrl.startswith("marl")
if marl:
    POL = RL.NumpyPolicy(os.path.join(ROOT, "policies", f"{ctrl}.json")); MARL_DT = int(POL.meta.get("dt", 120))
frng = _random.Random(1000 + seed)
fault_log = {"injected": 0}
use_verify = agentic and ctrl != "agentic_noverify"
use_coord = agentic and ctrl != "agentic_nocoord" and not rule
use_memory = agentic and ctrl != "agentic_nomemory" and not rule
use_trigger = agentic
jllm = A2.LLM(JUNCTION_MODEL) if use_llm and not rule else None
cllm = A2.LLM(COORD_MODEL) if use_coord else None
J_NAMES = sorted({names[t] for t in tls_ids})
mem = A.Memory()
twin = A.Twin(traci, list(base), tls_ids, JC, net, os.path.join(tmp, "state.xml")) if use_twin else None

# --------------------------------------------------------------- scenario events
olaya = [e for e in net.getEdges() if "Olaya" in (e.getName() or "") and e.getLaneNumber() >= 3]
def edge_near(lon, lat, cands):
    x, y = net.convertLonLat2XY(lon, lat)
    return min(cands, key=lambda e: min(math.hypot(px - x, py - y) for px, py in e.getShape()))
inc_edge = None
if scen == "incident":
    sb = [e for e in olaya if (lambda s: s[-1][1] < s[0][1])(e.getShape())]   # southbound (y decreasing)
    inc_edge = edge_near(46.6820, 24.7000, sb or olaya)
INC_T0, INC_T1 = 1500, 2400
J_by_name = {j.name: j for j in J.values()}
AREA_LANES = sorted({l for t in tls_ids for l in tc.trafficlight.getControlledLanes(t)})

def events_for(now, tlsid=None):
    ev = []
    if scen == "incident" and INC_T0 <= now < INC_T1:
        ev.append(f"Traffic operations centre: crash on {inc_edge.getName()} southbound near Musa Bin Nusair St / Tahlia St, "
                  f"2 of {inc_edge.getLaneNumber()} lanes blocked since {INC_T0 // 60} min, clearance expected at {INC_T1 // 60} min.")
    if scen == "metro" and 1500 <= now < 2700:
        ev.append("Riyadh Metro operations: event crowd at Alinma Bank, Bank Albilad and King Fahad Library stations "
                  "(Line 1, under Olaya St) from 25 to 45 min; expect curbside pick-ups blocking the right lane of Olaya St.")
    if scen == "emergency":
        for v in tc.vehicle.getIDList():
            if v.startswith("ambulance"):
                nxt = tc.vehicle.getNextTLS(v)
                for (tid, li, dist, st) in nxt[:3]:
                    if tlsid is None or tid == tlsid:
                        ev.append(f"Ambulance {v} approaching {names.get(tid, tid)} in {int(dist)} m (link {li}).")
    return ev

def spillback():
    sp = {}
    for j in J.values():
        for k in range(j.n):
            for l in j.out_lanes[k]:
                try:
                    if tc.lane.getLastStepOccupancy(l) > 0.6 and tc.lane.getLastStepMeanSpeed(l) < 2.0:
                        sp[(j.id, k)] = True
                except Exception:
                    pass
    return sp

# --------------------------------------------------------------- coordinator directive -> plan biases
def directive_bias(d):
    out = {}
    mode = (d or {}).get("mode", "normal")
    tg = set(str(x) for x in d.get("targets")) if d and isinstance(d.get("targets"), list) else set()
    for t, j in J.items():
        w = [1.0] * j.n
        if mode in ("green_wave_NB", "green_wave_SB"):
            dr = mode[-2:]
            for k in range(j.n):
                if "Olaya" in j.labels[k] and dr in j.labels[k]:
                    w[k] = 1.5
        elif mode == "flush" and j.name in tg:
            q = j.queues({})
            k = max(range(j.n), key=lambda k: q[k]); w[k] = 1.6
        elif mode == "gate" and j.name in tg:
            for k in range(j.n):
                if any(tc.lane.getLastStepOccupancy(l) > 0.5 for l in j.out_lanes[k]):
                    w[k] = 0.6
        out[t] = w
    return out

def emergency_priorities(now):
    pr = {}
    for v in tc.vehicle.getIDList():
        if v.startswith("ambulance"):
            for (tid, li, dist, st) in tc.vehicle.getNextTLS(v)[:2]:
                if tid in J and dist < 400:
                    j = J[tid]
                    k = next((k for k in range(j.n) if li in j.phase_links[k]), None)
                    if k is not None:
                        pr[tid] = k
    return pr

# --------------------------------------------------------------- main loop
dec_log = open(os.path.join(RD, "decisions.jsonl"), "w")
ts = [["time", "halting_agent_area", "vehicles", "arrived_cum"]]
arrived = 0
directive, d_text, coord_bias = None, "", {}
last_consult = {t: -1e9 for t in J}
last_events = {t: [] for t in J}
pending_mem = []
stats = {"llm_calls": 0, "verify_reject": 0, "verify_pass": 0, "twin_evals": 0, "twin_rejected": 0,
         "triggers": 0, "coord_calls": 0, "applied": 0}
t0 = time.time()
SNAP = os.environ.get("SNAP")
if SNAP:
    SNAP_T0, SNAP_T1, SNAP_DT = 1200, 2700, 4; SNAP_R = float(os.environ.get("SNAP_R", "1300"))
    snx, sny = net.convertLonLat2XY(46.6820, 24.7000)
    snap_tls = [t for t in tc.trafficlight.getIDList()]
    snap_f = open(os.path.join(RD, "snap.jsonl"), "w")
for step in range(END):
    tc.simulationStep()
    now = tc.simulation.getTime()
    arrived += tc.simulation.getArrivedNumber()
    if scen == "incident" and now == INC_T0:
        for i in range(2):
            vid = f"crash{i}"
            tc.route.add(f"r_{vid}", [inc_edge.getID()])
            tc.vehicle.add(vid, f"r_{vid}", typeID="car", departPos=str(inc_edge.getLength() * 0.5), departLane=str(i))
            tc.vehicle.setStop(vid, inc_edge.getID(), pos=inc_edge.getLength() * 0.5 + 5, laneIndex=i, duration=INC_T1 - INC_T0)
    cache = {}
    for j in J.values():
        j.step(now, cache)
    # emergency priority from the agents' plans (agentic) is applied through the coordinator mode "emergency"
    if use_llm and now % EPOCH == 0 and WARMUP_S // 2 <= now < DEMAND_S + 300:
        sp = spillback()
        # 1) coordinator
        if use_coord:
            obs = [f"Time {int(now)} s."]
            for t, j in J.items():
                q = j.queues(cache)
                obs.append(f"{j.name}: total queue {sum(q)} veh, longest phase queue {max(q)} veh, spillback {'yes' if any(sp.get((t, k)) for k in range(j.n)) else 'no'}.")
            for e in events_for(now):
                obs.append("Event: " + e)
            if use_schema:
                dec, raw = cllm.chat(A2.COORD_SYSTEM, "\n".join(obs), num_predict=220, schema=A2.coord_schema(J_NAMES))
                if not isinstance(dec, dict): dec = {}
            else:
                dec, raw = cllm.chat(A.COORD_SYSTEM, "\n".join(obs), num_predict=360)
                if not isinstance(dec, dict): dec = {}
            stats["coord_calls"] += 1
            ok, why = (True, [])
            if use_verify:
                why = []
                for e in ((dec.get("evidence") or []) if isinstance(dec.get("evidence") or [], list) else [None])[:4]:
                    if not isinstance(e, dict): why.append("coord_evidence_format"); continue
                    jj = J_by_name.get(str(e.get("junction")))
                    try:
                        if jj is None or abs(float(e.get("queue")) - sum(jj.queues(cache))) > max(3, 0.25 * sum(jj.queues(cache))):
                            why.append("coord_evidence_mismatch")
                    except Exception:
                        why.append("coord_evidence_format")
                if dec.get("mode") not in ("normal", "green_wave_NB", "green_wave_SB", "flush", "gate", "emergency"):
                    why.append("coord_mode")
                ok = not why
            if ok:
                directive = dec
                coord_bias = directive_bias(dec)
                d_text = f"{dec.get('mode')} {', '.join(map(str, dec.get('targets') or []))[:150]} ({str(dec.get('reason'))[:120]})"
            dec_log.write(json.dumps({"t": now, "agent": "coordinator", "obs": obs, "reply": raw[:2000], "accepted": ok, "why": why}) + "\n")
        # 2) junction agents
        proposals = {}
        for t, j in J.items():
            ev = events_for(now, t) + ([e for e in events_for(now) if "crash" in e or "Metro" in e] if scen in ("incident", "metro") else [])
            q = j.queues(cache)
            trig = (ev != last_events[t]) or any(sp.get((t, k)) for k in range(j.n)) or max(q) >= 12 or \
                   (now - last_consult[t] >= HEARTBEAT)
            if use_trigger and not trig:
                continue
            stats["triggers"] += 1
            key = mem.key(j, q, ev)
            mlines = mem.recall(key) if use_memory else []
            text, q = A.observe_junction(j, cache, tc, now, ev, d_text if use_coord else "", mlines, sp)
            if rule:
                mq = max(q) if q else 0
                dec = {"weights": [round(0.5 + 1.5 * qk / mq, 2) if mq > 0 else 1.0 for qk in q], "priority": None,
                       "evidence": [{"phase": k, "queue": qk} for k, qk in enumerate(q)], "reason": "queue-proportional rule"}
                raw = json.dumps(dec)
            elif use_schema:
                dec, raw = jllm.chat(A2.JUNCTION_SYSTEM, text, schema=A2.junction_schema(j.n))
                if not isinstance(dec, dict): dec = {}
            else:
                dec, raw = jllm.chat(A.JUNCTION_SYSTEM, text)
                if not isinstance(dec, dict): dec = {}
            if FAULT > 0 and not rule and frng.random() < FAULT:
                dec = A2.inject_fault(dec, q, FAULT_KIND, frng); raw = json.dumps(dec); fault_log["injected"] += 1
            last_consult[t], last_events[t] = now, ev
            ok, why = A.verify(dec, j, q, ev, strict=use_verify)
            stats["verify_pass" if ok else "verify_reject"] += 1
            rec = {"t": now, "agent": t, "name": j.name, "obs": text, "reply": raw[:2000], "accepted": ok, "why": why}
            if ok:
                try:
                    w = [float(x) for x in dec["weights"]][:j.n]
                    g = [float(x) for x in (dec.get("max_green") or j.max_green)][:j.n]
                    if len(g) != j.n: g = list(j.max_green)
                    if len(w) == j.n:
                        pr = dec.get("priority")
                        p = {"weights": w, "max_green": [int(max(20, min(90, x))) for x in g]}
                        if pr is not None and str(pr).lstrip("-").isdigit() and 0 <= int(pr) < j.n:
                            p.update(priority=int(pr), priority_until=now + min(120, float(dec.get("priority_s") or 60)))
                        proposals[t] = p
                        rec["proposal"] = p
                        if use_memory:
                            pending_mem.append((mem.add(key, now, w, sum(q)), t))
                except Exception as e:
                    rec["accepted"] = False; rec["why"] = why + ["parse"]
            dec_log.write(json.dumps(rec) + "\n")
        # 3) combine coordinator bias with agent proposals, check in the digital twin, apply
        cand_new = {}
        for t, j in J.items():
            cb = coord_bias.get(t, [1.0] * j.n)
            if t in proposals:
                p = dict(proposals[t]); p["weights"] = [a * c for a, c in zip(p["weights"], cb)]
                cand_new[t] = p
            elif use_coord:
                cand_new[t] = {"weights": cb}
        if cand_new:
            accept = True
            if use_twin and twin_select:
                rule_c = {}
                for t, j in J.items():
                    qq = j.queues(cache); mq = max(qq) if qq else 0
                    cb = coord_bias.get(t, [1.0] * j.n)
                    rule_c[t] = {"weights": [(0.5 + 1.5 * qk / mq if mq > 0 else 1.0) * c for qk, c in zip(qq, cb)]}
                sc = twin.evaluate(tc, J, [{}, cand_new, rule_c], horizon=300)
                stats["twin_evals"] += 3
                best = min(range(3), key=lambda i: sc[i])
                dec_log.write(json.dumps({"t": now, "agent": "twin", "scores": sc, "choice": ["keep", "llm", "rule"][best],
                                          "score_keep": sc[0], "score_new": sc[1], "accepted": best == 1}) + "\n")
                if best != 1: stats["twin_rejected"] += 1
                accept = best != 0
                if best == 2: cand_new = rule_c
            elif use_twin:
                sc = twin.evaluate(tc, J, [{}, cand_new])
                stats["twin_evals"] += 2
                accept = sc[1] <= sc[0] * 1.02
                dec_log.write(json.dumps({"t": now, "agent": "twin", "score_keep": sc[0], "score_new": sc[1], "accepted": accept}) + "\n")
                if not accept:
                    stats["twin_rejected"] += 1
            if accept:
                for t, p in cand_new.items():
                    J[t].set_plan(weights=p.get("weights"), max_green=p.get("max_green"),
                                  priority=p.get("priority"), until=p.get("priority_until"))
                stats["applied"] += len(cand_new)
        # memory outcomes for cases created one epoch ago
        if use_memory:
            for case, t in pending_mem[:]:
                if now - case["t"] >= EPOCH:
                    q1 = sum(J[t].queues(cache)); case["outcome"] = (q1 - case["q0"]) / max(5, case["q0"])
                    pending_mem.remove((case, t))
    if marl and now % MARL_DT == 0 and WARMUP_S // 2 <= now < DEMAND_S + 300:
        sp = spillback()
        evs = events_for(now)
        for t, j in J.items():
            amb = [e for e in events_for(now, t) if "mbulance" in e]
            x = RL.observe(j, tc, cache, sp, [e for e in evs if "crash" in e or "Metro" in e] + amb)
            a = POL.act(x, RL.action_mask(min(j.n, RL.MAXP)))
            j.set_plan(weights=RL.action_weights(a, j.n))
        stats["triggers"] += len(J)
    # emergency priority: in the agentic controller the coordinator's "emergency" mode (or the event-aware junction
    # agents) clear the ambulance route; implemented as bounded priority requests on the next signals of its route
    if agentic and scen == "emergency" and directive and directive.get("mode") == "emergency":
        for t, k in emergency_priorities(now).items():
            J[t].set_plan(priority=k, until=now + 30)
    if SNAP and SNAP_T0 <= now <= SNAP_T1 and now % SNAP_DT == 0:   # vehicle and signal snapshots for the video
        vs_ = []
        for v in tc.vehicle.getIDList():
            x, y = tc.vehicle.getPosition(v)
            if abs(x - snx) < SNAP_R and abs(y - sny) < SNAP_R:
                vs_.append([round(x, 1), round(y, 1), round(tc.vehicle.getAngle(v)), round(tc.vehicle.getSpeed(v), 1), tc.vehicle.getTypeID(v)[:3]])
        snap_f.write(json.dumps({"t": int(now), "veh": vs_, "tls": {t: tc.trafficlight.getRedYellowGreenState(t) for t in snap_tls}}) + "\n")
    if GUI and GUI_T0 - GUI_DT <= now <= GUI_T1 and now % GUI_DT == 0:
        if not DEMO:                              # in a demo the viewer pans and zooms freely
            tc.gui.setOffset("View #0", gx, gy); tc.gui.setZoom("View #0", float(os.environ.get("GUI_ZOOM", "600")))
        for v in tc.vehicle.getIDList():          # halting vehicles red, moving vehicles by type
            if v.startswith("crash"): tc.vehicle.setColor(v, (40, 40, 40, 255)); continue
            if tc.vehicle.getSpeed(v) < 0.5: tc.vehicle.setColor(v, (215, 40, 40, 255))
            elif "bus" in tc.vehicle.getTypeID(v): tc.vehicle.setColor(v, (142, 68, 173, 255))
            elif "ev" in tc.vehicle.getTypeID(v).lower(): tc.vehicle.setColor(v, (46, 158, 106, 255))
            else: tc.vehicle.setColor(v, (59, 111, 182, 255))
    if GUI and not DEMO and GUI_T0 <= now <= GUI_T1 and now % GUI_DT == 0:
        tc.gui.screenshot("View #0", os.path.join(FR_DIR, f"f{int(now):05d}.png"))
        if now >= GUI_T1:
            break
    if now % 60 == 0:
        h = sum(tc.lane.getLastStepHaltingNumber(l) for l in AREA_LANES)
        ts.append([int(now), h, tc.vehicle.getIDCount(), arrived])
    if now >= DEMAND_S and tc.simulation.getMinExpectedNumber() == 0:
        break
wall = time.time() - t0
try: pending_end = len(tc.simulation.getPendingVehicles())
except Exception: pending_end = -1
in_net_end = tc.vehicle.getIDCount()
traci.switch("main"); tc.close()
if twin: twin.conn.close()
dec_log.close()
if SNAP: snap_f.close()
with open(os.path.join(RD, "timeseries.csv"), "w", newline="") as f:
    csv.writer(f).writerows(ts)

# --------------------------------------------------------------- metrics
rows = []
for t in ET.parse(trip).getroot().iter("tripinfo"):
    if float(t.get("depart")) < WARMUP_S or t.get("id").startswith("crash"):
        continue
    em = t.find("emissions")
    rows.append(dict(id=t.get("id"), type=t.get("vType"), dur=float(t.get("duration")), wait=float(t.get("waitingTime")),
                     ddelay=float(t.get("departDelay", 0)),
                     loss=float(t.get("timeLoss")), stops=int(t.get("waitingCount")), length=float(t.get("routeLength")),
                     arrived=float(t.get("arrival", -1)) >= 0, elec=float(em.get("electricity_abs", 0)) if em is not None else 0.0,
                     co2=float(em.get("CO2_abs", 0)) if em is not None else 0.0))
os.remove(trip)
def mean(xs): return sum(xs) / len(xs) if xs else float("nan")
fin = [r for r in rows if r["arrived"]]
ev = [r for r in fin if r["type"] == "ev" and r["length"] > 200]
ice = [r for r in fin if r["type"] == "car" and r["length"] > 200]
bus = [r for r in fin if r["type"] == "bus"]
amb = [r for r in fin if r["type"] == "emergency"]
S = {"scenario": scen, "controller": ctrl, "seed": seed, "scale": scale, "vehicles": len(rows), "finished": len(fin),
     "unfinished": len(rows) - len(fin),
     "mean_travel_s": mean([r["dur"] for r in fin]), "mean_wait_s": mean([r["wait"] for r in fin]),
     "mean_delay_s": mean([r["loss"] for r in fin]), "mean_stops": mean([r["stops"] for r in fin]),
     "tti": sum(r["dur"] for r in fin) / max(1e-9, sum(r["dur"] - r["loss"] for r in fin)),
     "ev_wh_per_km": 1000 * sum(r["elec"] for r in ev) / max(1e-9, sum(r["length"] for r in ev)),
     "ice_co2_g_per_km": sum(r["co2"] for r in ice) / max(1e-9, sum(r["length"] for r in ice)),
     "bus_delay_s": mean([r["loss"] for r in bus]), "ambulance_travel_s": mean([r["dur"] for r in amb]),
     "ambulance_delay_s": mean([r["loss"] for r in amb]),
     "switches": sum(j.switches for j in J.values()), "shield_events": sum(j.shield_events for j in J.values()),
     "llm_calls": (jllm.calls if jllm else 0) + (cllm.calls if cllm else 0),
     "llm_latency_mean_s": mean((jllm.lat if jllm else []) + (cllm.lat if cllm else [])),
     "wall_s": wall, **{k: v for k, v in stats.items() if k != "llm_calls"},
     "mean_delay_all_s": mean([r["loss"] for r in rows]),
     "total_delay_s": mean([r["loss"] + r["ddelay"] for r in rows]),
     "mean_depart_delay_s": mean([r["ddelay"] for r in rows]),
     "pending_end": pending_end, "in_network_end": in_net_end,
     "faults_injected": fault_log["injected"], "fault": FAULT, "fault_kind": FAULT_KIND if FAULT > 0 else "",
     "model": JUNCTION_MODEL, "schema_fallbacks": (jllm.fallbacks if jllm else 0) + (cllm.fallbacks if cllm else 0)}
json.dump(S, open(os.path.join(RD, "summary.json"), "w"), indent=1)
sp = os.path.join(OUT, "calibration.csv" if os.environ.get("CALIB") else "gui_runs.csv" if os.environ.get("GUI") or os.environ.get("DEMO") else "summary.csv")
new = not os.path.exists(sp)
with open(sp, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(S.keys()), extrasaction="ignore")
    if new: w.writeheader()
    w.writerow(S)
print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in S.items()}))
