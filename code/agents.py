"""Agentic layer: LLM junction agents, a corridor coordinator agent, an evidence verifier,
an episodic memory and a SUMO digital twin used for look-ahead checks before plans are executed."""
import json, time, urllib.request, re, os
from common import LLM_URL

JUNCTION_SYSTEM = """You are the signal-plan agent of ONE signalised junction in the Olaya district of Riyadh.
A deterministic actuated controller with fixed clearance times switches the lights; you only set its plan
parameters for the next few minutes:
- "weights": one number per phase between 0.5 and 2.0 that scales that phase's maximum green
  (1.0 = unchanged, above 1 lets the phase stay green longer, below 1 cuts it shorter),
- "priority": a phase index to serve next for a bus, an emergency vehicle or to flush a queue, or null,
- "priority_s": how long the priority request lasts (0-120 s).
Favour phases with long queues or long waits, protect downstream links that are spilling back, react to reported
incidents, emergency vehicles, buses and metro crowds, and follow the coordinator directive unless local evidence
clearly contradicts it.
Reply with JSON only: {"weights": [...], "priority": null, "priority_s": 0,
"evidence": [{"phase": k, "queue": n}], "reason": "<= 25 words"}.
The evidence must list the phase(s) your decision relies on with the queue value COPIED from the observation."""

COORD_SYSTEM = """You are the corridor coordinator for the signalised junctions of the Olaya district in Riyadh
(Olaya St, King Fahd Rd, Al Takhassousi St and the cross streets Al Urubah, Musa Bin Nusair, Tahlia, Prince Sultan,
Makkah Rd). Every few minutes you set the corridor strategy for the junction agents:
"mode": one of "normal", "green_wave_NB", "green_wave_SB" (favour Olaya St through traffic northbound or southbound),
"flush" (clear the queues at the target junctions), "gate" (hold traffic upstream of the target junctions to stop
spillback), "emergency" (give way to an emergency vehicle along its route).
Reply with JSON only: {"mode": "...", "targets": ["junction name", ...at most 3], "evidence": [{"junction": "name",
"queue": n}, ...at most 3], "reason": "<= 30 words"}. Names and evidence values must be COPIED from the observation."""


class LLM:
    def __init__(self, model, timeout=60):
        self.model, self.timeout = model, timeout
        self.calls, self.lat = 0, []

    def chat(self, system, user, num_predict=220):
        body = {"model": self.model, "stream": False, "format": "json",
                "options": {"temperature": 0, "seed": 7, "num_predict": num_predict, "num_ctx": 4096}, "keep_alive": "30m",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        t0 = time.time()
        req = urllib.request.Request(LLM_URL + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                txt = json.loads(r.read())["message"]["content"]
        except Exception as e:
            txt = json.dumps({"error": str(e)[:120]})
        self.calls += 1; self.lat.append(time.time() - t0)
        try:
            return json.loads(txt), txt
        except Exception:
            m = re.search(r"\{.*\}", txt, re.S)
            try:
                return (json.loads(m.group(0)) if m else {}), txt
            except Exception:
                return {}, txt


def observe_junction(J, cache, tc, now, events, directive, memory_lines, spill):
    q = J.queues(cache)
    lines = [f"Time {int(now)} s. Junction: {J.name}. Current green: phase {J.cur} for {int(J.t_stage)} s."]
    for k in range(J.n):
        lanes = J.in_lanes[k]
        veh = sum(tc.lane.getLastStepVehicleNumber(l) for l in lanes)
        wait = max([tc.lane.getWaitingTime(l) for l in lanes] or [0])
        ev = sum(1 for l in lanes for v in tc.lane.getLastStepVehicleIDs(l) if tc.vehicle.getTypeID(v) == "ev" and tc.vehicle.getSpeed(v) < 0.5)
        bus = any(tc.vehicle.getTypeID(v) == "bus" for l in lanes for v in tc.lane.getLastStepVehicleIDs(l))
        sp = "yes" if spill.get((J.id, k)) else "no"
        lines.append(f"Phase {k} [{J.labels[k]}]: queue {q[k]} veh, {veh} on approach, longest wait {int(wait)} s, "
                     f"EVs waiting {ev}{', BUS present' if bus else ''}, downstream spillback {sp}, weight {J.weights[k]:.2f}.")
    if directive:
        lines.append("Coordinator directive: " + directive)
    for e in events:
        lines.append("Event: " + e)
    for m in memory_lines:
        lines.append("Past case: " + m)
    lines.append(f"Return a weights list with exactly {J.n} numbers.")
    return "\n".join(lines), q


def verify(dec, J, q, events, strict=True):
    """Deterministic check of an agent proposal: schema, bounds and evidence faithfulness."""
    why = []
    w = dec.get("weights"); g = dec.get("max_green")
    if not isinstance(w, list) or len(w) != J.n:
        why.append("weights_len")
    if g is not None and (not isinstance(g, list) or len(g) != J.n):
        why.append("max_green_len")
    ev = dec.get("evidence") or []
    if not isinstance(ev, list) or not ev:
        why.append("no_evidence")
    else:
        for e in ev[:4]:
            try:
                k, val = int(e.get("phase")), float(e.get("queue"))
            except Exception:
                why.append("evidence_format"); continue
            if not 0 <= k < J.n:
                why.append("evidence_phase"); continue
            if abs(val - q[k]) > max(2.0, 0.25 * q[k]):
                why.append(f"evidence_mismatch_p{k}")
    pr = dec.get("priority")
    if pr is not None:
        try:
            pr = int(pr)
            if not 0 <= pr < J.n: why.append("priority_phase")
            elif q[pr] < 5 and not events: why.append("priority_unjustified")
        except Exception:
            why.append("priority_format")
    if isinstance(w, list) and len(w) == J.n:
        try:
            top = max(range(J.n), key=lambda k: float(w[k]))
            if float(w[top]) > 1.3 and q[top] == 0 and not events:
                why.append("favours_empty_phase")
        except Exception:
            why.append("weights_format")
    return (len(why) == 0) if strict else True, why


class Memory:
    """Episodic memory: (junction, situation key) -> past plans and their measured outcome."""
    def __init__(self):
        self.cases = []

    @staticmethod
    def key(J, q, events):
        dom = max(range(J.n), key=lambda k: q[k]) if any(q) else -1
        etype = "incident" if any("crash" in e or "lanes blocked" in e for e in events) else \
                "metro" if any("Metro" in e for e in events) else \
                "emergency" if any("mbulance" in e for e in events) else "none"
        return (J.id, etype, dom)

    def recall(self, key, k=2):
        c = [x for x in self.cases if x["key"] == key and x.get("outcome") is not None]
        c.sort(key=lambda x: x["outcome"])
        return [f"t={x['t']} weights {x['weights']} -> queue change {x['outcome']:+.0%}" for x in c[:k]]

    def add(self, key, t, weights, q0):
        self.cases.append({"key": key, "t": int(t), "weights": [round(float(v), 2) for v in weights], "q0": q0, "outcome": None})
        return self.cases[-1]


class Twin:
    """Digital twin: a second SUMO instance that loads the live state and simulates candidate plans ahead."""
    def __init__(self, traci, cmd, tls_ids, Junction, net, state_file):
        traci.start(cmd, label="twin")
        self.conn = traci.getConnection("twin")
        self.J = {t: Junction(self.conn, t, net=net) for t in tls_ids}
        traci.switch("main")
        self.state_file = state_file
        self.evals = 0

    def evaluate(self, main_conn, main_J, candidates, horizon=120):
        main_conn.simulation.saveState(self.state_file)
        snaps = {t: j.snapshot() for t, j in main_J.items()}
        scores = []
        for cand in candidates:
            self.conn.simulation.loadState(self.state_file)
            for t, j in self.J.items():
                s = dict(snaps[t]); s.update(cand.get(t, {}))
                j.restore(s)
            tot, n = 0.0, 0
            now = self.conn.simulation.getTime()
            for s in range(horizon):
                self.conn.simulationStep()
                cache = {}
                for j in self.J.values():
                    j.step(now + s + 1, cache)
                if s % 10 == 9:
                    tot += sum(cache.get(l, self.conn.lane.getLastStepHaltingNumber(l)) for j in self.J.values() for l in j.all_in); n += 1
            scores.append(tot / max(1, n))
            self.evals += 1
        return scores


# ---------------------------------------------------------------- hierarchical coordination (corridor + district)
CORRIDOR_SYSTEM = """You are the coordinator of ONE corridor of signalised junctions in the Olaya district of Riyadh.
Every few minutes you set the strategy for the junctions of your corridor only:
"mode": one of "normal", "green_wave_NB", "green_wave_SB" (favour Olaya St through traffic northbound or southbound),
"flush" (clear the queues at the target junctions), "gate" (hold traffic upstream of the target junctions to stop
spillback), "emergency" (give way to an emergency vehicle along its route).
Reply with JSON only: {"mode": "...", "targets": ["junction name", ...at most 2], "evidence": [{"junction": "name",
"queue": n}, ...at most 2], "reason": "<= 20 words"}. Names and evidence values must be COPIED from the observation
and must belong to your corridor."""

DISTRICT_SYSTEM = """You are the district coordinator above several corridor coordinators in the Olaya district of
Riyadh. You see one summary line per corridor, including the mode its coordinator chose, and the reported events.
Decide whether a district-wide mode should override the corridors:
"mode": "none" (keep each corridor's own mode), "emergency", "green_wave_NB" or "green_wave_SB";
"corridors": the corridors the override applies to (at most 3 names, copied from the observation).
Reply with JSON only: {"mode": "...", "corridors": ["corridor name", ...], "reason": "<= 20 words"}."""
