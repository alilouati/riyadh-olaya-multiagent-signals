"""Run one experiment.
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
from sim_core import Junction, ActJunction
import agents as A

scen, ctrl, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
scale = float(sys.argv[4]) if len(sys.argv) > 4 else float(json.load(open(os.path.join(OUT, "calibration.json")))["scale"]) \
    if os.path.exists(os.path.join(OUT, "calibration.json")) else 1.0
JUNCTION_MODEL = os.environ.get("JUNCTION_MODEL", "llama3.2:latest")
COORD_MODEL = os.environ.get("COORD_MODEL", "llama3.2:latest")
EPOCH = 120            # agent decision epoch (s)
HEARTBEAT = 360        # an untriggered junction agent is still consulted at least this often (agentic)
END = DEMAND_S + CLEAR_S

rid = f"{scen}_{ctrl}_s{seed}_x{scale:g}" + ("_gui" if os.environ.get("GUI") else "")
RD = os.path.join(OUT, "runs", rid); os.makedirs(RD, exist_ok=True)
tmp = tempfile.mkdtemp(prefix="olaya_")
rou = os.path.join(SIM, "routes", f"{'peak' if scen == 'incident' else scen}_s{seed}_x{scale:g}.rou.xml")
if not os.path.exists(rou):
    import subprocess
    subprocess.run([sys.executable, os.path.join(ROOT, "02_demand.py"), str(scale), str(seed), "peak" if scen == "incident" else scen], check=True)
ON_ACT = ctrl == "actuated" or ctrl.startswith("llm") or ctrl.startswith("agentic") or ctrl == "rule_twin"
net_file = os.path.join(SIM, "olaya_actuated.net.xml" if ON_ACT else "olaya_delaybased.net.xml" if ctrl == "delaybased" else "olaya.net.xml")
base = [b("sumo"), "-n", net_file, "-r", rou, "-a", os.path.join(SIM, "bus.add.xml"), "--seed", str(seed),
        "--time-to-teleport", "300", "--ignore-route-errors", "--no-step-log", "--no-warnings",
        "--waiting-time-memory", "900", "--device.rerouting.probability", "0.3", "--device.rerouting.period", "120",
        "--end", str(END)]
trip = os.path.join(tmp, "tripinfo.xml")
cmd = base + ["--tripinfo-output", trip, "--tripinfo-output.write-unfinished", "--device.emissions.probability", "1"]
GUI = os.environ.get("GUI")
FR_DIR = os.path.join(OUT, "video_frames", rid)
if GUI:
    os.makedirs(FR_DIR, exist_ok=True)
    cmd = [b("sumo-gui")] + cmd[1:] + ["--start", "--quit-on-end", "--delay", "0", "--window-size", "1280,800"]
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
    GUI_T0, GUI_T1, GUI_DT = (int(x) for x in os.environ.get("GUI_T", "1440,2640,6").split(","))
adaptive = ctrl not in ("fixed", "actuated", "delaybased")
JC = ActJunction if ON_ACT else Junction
J = {t: JC(tc, t, names[t], net) for t in tls_ids} if adaptive else {}

rule = ctrl == "rule_twin"                 # same pipeline, LLM replaced by a queue-proportional rule
use_llm = ctrl.startswith("llm") or ctrl.startswith("agentic") or rule
agentic = ctrl.startswith("agentic") or rule
use_twin = agentic and ctrl != "agentic_notwin"
use_verify = agentic and ctrl != "agentic_noverify"
use_coord = agentic and ctrl != "agentic_nocoord" and not rule
use_memory = agentic and ctrl != "agentic_nomemory" and not rule
use_trigger = agentic and ctrl != "agentic_notrigger"
hier = ctrl == "agentic_hier"                 # corridor coordinators + district coordinator instead of one coordinator
jllm = A.LLM(JUNCTION_MODEL) if use_llm and not rule else None
cllm = A.LLM(COORD_MODEL) if use_coord else None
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
# corridor groups for hierarchical coordination: the two long arterials keep their own corridor, the remaining
# junctions are split into west and east groups by their position relative to Olaya Street
GROUP = {}
if hier:
    def _pos(j):
        pts = [net.getLane(l).getShape()[-1] for l in j.all_in if l]
        return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)) if pts else (0, 0)
    mains = {m["tls"]: m["main"] for m in tmap if m["tls"]}
    ol = [_pos(j)[0] for t, j in J.items() if mains.get(t) == "Olaya St"]
    olx = sum(ol) / len(ol) if ol else 0
    for t, j in J.items():
        m = mains.get(t, "")
        GROUP[t] = "Olaya St" if m == "Olaya St" else "Al Takhassousi St" if m == "Al Takhassousi St" else \
                   ("West junctions" if _pos(j)[0] < olx else "East junctions")
GROUPS = sorted(set(GROUP.values()))
group_dir = {g: None for g in GROUPS}; group_last = {g: -1e9 for g in GROUPS}; group_ev = {g: [] for g in GROUPS}
district_dir = {"mode": "none", "corridors": []}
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
d_text_g = {}
# runtime monitor of the regimented norms (Propositions 1-2): phase order, minimum greens, clearance, longest red
MON = {"phase_ends": 0, "green_ends": 0, "min_green_viol": 0, "clearance_viol": 0, "order_viol": 0}
mon_state = {}
if ON_ACT:
    for t in tls_ids:
        lg = tc.trafficlight.getAllProgramLogics(t)[0]
        mon_state[t] = {"base": [(ph.state, float(ph.minDur), float(ph.duration)) for ph in lg.phases], "p": tc.trafficlight.getPhase(t),
                        "since": 0.0, "red_since": {}}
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
    if mon_state and step % 1 == 0:
        for t, m in mon_state.items():
            p = tc.trafficlight.getPhase(t)
            if p != m["p"]:
                dur = now - m["since"]; st0, mn0, d0 = m["base"][m["p"]]
                MON["phase_ends"] += 1
                is_green = "y" not in st0 and any(c in "Gg" for c in st0) and d0 >= 4
                if is_green:
                    MON["green_ends"] += 1
                    if dur + 1e-6 < mn0 and m["since"] > 0: MON["min_green_viol"] += 1
                elif m["since"] > 0 and abs(dur - d0) > 1.0 + 1e-6:
                    MON["clearance_viol"] += 1
                if p != (m["p"] + 1) % len(m["base"]): MON["order_viol"] += 1
                m["p"], m["since"] = p, now
    # emergency priority from the agents' plans (agentic) is applied through the coordinator mode "emergency"
    if use_llm and now % EPOCH == 0 and WARMUP_S // 2 <= now < DEMAND_S + 300:
        sp = spillback()
        # 1) coordinator
        if use_coord and hier:
            evs = events_for(now)
            for g in GROUPS:
                mem_t = [t for t in J if GROUP[t] == g]
                qs = {t: J[t].queues(cache) for t in mem_t}
                trig_g = (evs != group_ev[g]) or any(sp.get((t, k)) for t in mem_t for k in range(J[t].n)) or \
                         any(max(q) >= 12 for q in qs.values()) or now - group_last[g] >= HEARTBEAT
                if not trig_g: continue
                obs = [f"Time {int(now)} s. Corridor: {g}."]
                for t in mem_t:
                    q = qs[t]
                    obs.append(f"{J[t].name}: total queue {sum(q)} veh, longest phase queue {max(q)} veh, spillback {'yes' if any(sp.get((t, k)) for k in range(J[t].n)) else 'no'}.")
                for e in evs: obs.append("Event: " + e)
                dec, raw = cllm.chat(A.CORRIDOR_SYSTEM, "\n".join(obs), num_predict=360)
                if not isinstance(dec, dict): dec = {}
                stats["coord_calls"] += 1; group_last[g], group_ev[g] = now, evs
                why = []
                if use_verify:
                    names_g = {J[t].name for t in mem_t}
                    for e in ((dec.get("evidence") or []) if isinstance(dec.get("evidence") or [], list) else [None])[:3]:
                        if not isinstance(e, dict): why.append("coord_evidence_format"); continue
                        jj = J_by_name.get(str(e.get("junction")))
                        try:
                            if jj is None or jj.name not in names_g or abs(float(e.get("queue")) - sum(jj.queues(cache))) > max(3, 0.25 * sum(jj.queues(cache))):
                                why.append("coord_evidence_mismatch")
                        except Exception:
                            why.append("coord_evidence_format")
                    if dec.get("mode") not in ("normal", "green_wave_NB", "green_wave_SB", "flush", "gate", "emergency"):
                        why.append("coord_mode")
                ok = not why
                if ok: group_dir[g] = dec
                dec_log.write(json.dumps({"t": now, "agent": "coordinator", "level": "corridor", "group": g, "obs": obs, "reply": raw[:2000], "accepted": ok, "why": why}) + "\n")
            # district level: one line per corridor
            obs = [f"Time {int(now)} s."]
            for g in GROUPS:
                mem_t = [t for t in J if GROUP[t] == g]
                tq = sum(sum(J[t].queues(cache)) for t in mem_t); mq = max(max(J[t].queues(cache)) for t in mem_t)
                nsp = sum(1 for t in mem_t if any(sp.get((t, k)) for k in range(J[t].n)))
                obs.append(f"{g}: {len(mem_t)} junctions, total queue {tq} veh, worst junction queue {mq} veh, {nsp} spilling back, corridor mode {(group_dir[g] or {}).get('mode', 'normal')}.")
            for e in evs: obs.append("Event: " + e)
            dec, raw = cllm.chat(A.DISTRICT_SYSTEM, "\n".join(obs), num_predict=200)
            if not isinstance(dec, dict): dec = {}
            def _corr(c):   # corridor names are matched leniently (case, the word "corridor")
                c = str(c).lower().replace(" corridor", "").strip()
                return next((g for g in GROUPS if g.lower() == c or g.lower().startswith(c) or c.startswith(g.lower())), None)
            dec["corridors"] = [g for g in (_corr(c) for c in (dec.get("corridors") if isinstance(dec.get("corridors"), list) else [])) if g]
            stats["coord_calls"] += 1
            why = [] if dec.get("mode") in ("none", "emergency", "green_wave_NB", "green_wave_SB") else ["coord_mode"]
            if not why and any(c not in GROUPS for c in (dec.get("corridors") or [])): why.append("coord_corridor")
            ok = not why or not use_verify
            if ok: district_dir = {"mode": dec.get("mode", "none"), "corridors": [c for c in (dec.get("corridors") or []) if c in GROUPS] or GROUPS}
            dec_log.write(json.dumps({"t": now, "agent": "coordinator", "level": "district", "obs": obs, "reply": raw[:2000], "accepted": ok, "why": why}) + "\n")
            # combine: corridor directive per group, district override where it applies
            coord_bias = {}
            for g in GROUPS:
                b1 = directive_bias(group_dir[g]) if group_dir[g] else {}
                dm = district_dir["mode"]
                b2 = directive_bias({"mode": dm, "targets": []}) if dm not in ("none", None) and g in district_dir["corridors"] else {}
                for t in J:
                    if GROUP[t] != g: continue
                    w1 = b1.get(t, [1.0] * J[t].n); w2 = b2.get(t, [1.0] * J[t].n)
                    coord_bias[t] = [a * c for a, c in zip(w1, w2)]
            gm = {g: (group_dir[g] or {}).get("mode", "normal") for g in GROUPS}
            directive = {"mode": "emergency"} if (district_dir["mode"] == "emergency" or "emergency" in gm.values()) else (directive or {"mode": "normal"})
            d_text_g = {g: f"corridor {gm[g]}" + (f", district {district_dir['mode']}" if district_dir["mode"] not in ("none", None) and g in district_dir["corridors"] else "") for g in GROUPS}
        elif use_coord:
            obs = [f"Time {int(now)} s."]
            for t, j in J.items():
                q = j.queues(cache)
                obs.append(f"{j.name}: total queue {sum(q)} veh, longest phase queue {max(q)} veh, spillback {'yes' if any(sp.get((t, k)) for k in range(j.n)) else 'no'}.")
            for e in events_for(now):
                obs.append("Event: " + e)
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
            dec_log.write(json.dumps({"t": now, "agent": "coordinator", "obs": obs, "reply": raw[:600], "accepted": ok, "why": why}) + "\n")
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
            text, q = A.observe_junction(j, cache, tc, now, ev, (d_text_g.get(GROUP.get(t), "") if hier else d_text) if use_coord else "", mlines, sp)
            if rule:
                mq = max(q) if q else 0
                dec = {"weights": [round(0.5 + 1.5 * qk / mq, 2) if mq > 0 else 1.0 for qk in q], "priority": None,
                       "evidence": [{"phase": k, "queue": qk} for k, qk in enumerate(q)], "reason": "queue-proportional rule"}
                raw = json.dumps(dec)
            else:
                dec, raw = jllm.chat(A.JUNCTION_SYSTEM, text)
                if not isinstance(dec, dict): dec = {}
            last_consult[t], last_events[t] = now, ev
            ok, why = A.verify(dec, j, q, ev, strict=use_verify)
            stats["verify_pass" if ok else "verify_reject"] += 1
            rec = {"t": now, "agent": t, "name": j.name, "obs": text, "reply": raw[:600], "accepted": ok, "why": why}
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
            if use_twin:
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
        tc.gui.setOffset("View #0", gx, gy); tc.gui.setZoom("View #0", float(os.environ.get("GUI_ZOOM", "600")))
        for v in tc.vehicle.getIDList():          # halting vehicles red, moving vehicles by type
            if v.startswith("crash"): tc.vehicle.setColor(v, (40, 40, 40, 255)); continue
            if tc.vehicle.getSpeed(v) < 0.5: tc.vehicle.setColor(v, (215, 40, 40, 255))
            elif "bus" in tc.vehicle.getTypeID(v): tc.vehicle.setColor(v, (142, 68, 173, 255))
            elif "ev" in tc.vehicle.getTypeID(v).lower(): tc.vehicle.setColor(v, (46, 158, 106, 255))
            else: tc.vehicle.setColor(v, (59, 111, 182, 255))
    if GUI and GUI_T0 <= now <= GUI_T1 and now % GUI_DT == 0:
        tc.gui.screenshot("View #0", os.path.join(FR_DIR, f"f{int(now):05d}.png"))
        if now >= GUI_T1:
            break
    if now % 60 == 0:
        h = sum(tc.lane.getLastStepHaltingNumber(l) for l in AREA_LANES)
        ts.append([int(now), h, tc.vehicle.getIDCount(), arrived])
    if now >= DEMAND_S and tc.simulation.getMinExpectedNumber() == 0:
        break
wall = time.time() - t0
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
     "wall_s": wall, **{k: v for k, v in stats.items() if k != "llm_calls"}}
json.dump({**S, **{"mon_" + k: v for k, v in MON.items()}}, open(os.path.join(RD, "summary.json"), "w"), indent=1)
sp = os.path.join(OUT, "calibration.csv" if os.environ.get("CALIB") else "gui_runs.csv" if os.environ.get("GUI") else "summary.csv")
new = not os.path.exists(sp)
with open(sp, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(S.keys()), extrasaction="ignore")
    if new: w.writeheader()
    w.writerow(S)
print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in S.items()}))
