"""Agentic layer, version 2: as agents.py, plus schema-constrained LLM outputs derived from the environment
(valid phase indices, number of weights, valid junction names, at most three coordinator targets), a JSON fallback
for servers without schema support, and fault injection for stress tests."""
import json, time, urllib.request, urllib.error, re, random
from common import LLM_URL
from agents import observe_junction, verify, Memory, Twin   # unchanged components

JUNCTION_SYSTEM = """You are the signal-plan agent of ONE signalised junction in the Olaya district of Riyadh.
A deterministic actuated controller with fixed clearance times switches the lights; you only set its plan
parameters for the next few minutes:
- "weights": exactly one number per phase of THIS junction, between 0.5 and 2.0, scaling that phase's maximum green
  (1.0 = unchanged, above 1 lets the phase stay green longer, below 1 cuts it shorter),
- "priority": a phase index of THIS junction to serve next for a bus, an emergency vehicle or to flush a queue, or null,
- "priority_s": how long the priority request lasts (0-120 s).
Phases are numbered from 0 as listed in the observation; a junction may have only one phase.
Favour phases with long queues or long waits, protect downstream links that are spilling back, react to reported
incidents, emergency vehicles, buses and metro crowds, and follow the coordinator directive unless local evidence
clearly contradicts it. Never give the largest weight to a phase with no queue unless an event requires it.
The evidence must list the phase(s) your decision relies on with the queue value COPIED from the observation."""

COORD_SYSTEM = """You are the corridor coordinator for the signalised junctions of the Olaya district in Riyadh
(Olaya St, King Fahd Rd, Al Takhassousi St and the cross streets Al Urubah, Musa Bin Nusair, Tahlia, Prince Sultan,
Makkah Rd). Every few minutes you set the corridor strategy for the junction agents:
"mode": one of "normal", "green_wave_NB", "green_wave_SB" (favour Olaya St through traffic northbound or southbound),
"flush" (clear the queues at the target junctions), "gate" (hold traffic upstream of the target junctions to stop
spillback), "emergency" (give way to an emergency vehicle along its route; use it only when an ambulance is reported).
Name at most three target junctions and at most three evidence items; names and queue values must be COPIED from the
observation. Keep the reason under 30 words."""

MODES = ["normal", "green_wave_NB", "green_wave_SB", "flush", "gate", "emergency"]


def junction_schema(n):
    idx = list(range(n))
    return {"type": "object",
            "properties": {
                "weights": {"type": "array", "items": {"type": "number", "minimum": 0.5, "maximum": 2.0}, "minItems": n, "maxItems": n},
                "priority": {"anyOf": [{"type": "null"}, {"type": "integer", "enum": idx}]},
                "priority_s": {"type": "integer", "minimum": 0, "maximum": 120},
                "evidence": {"type": "array", "minItems": 1, "maxItems": n,
                             "items": {"type": "object", "properties": {"phase": {"type": "integer", "enum": idx},
                                                                         "queue": {"type": "integer", "minimum": 0}},
                                       "required": ["phase", "queue"]}},
                "reason": {"type": "string", "maxLength": 160}},
            "required": ["weights", "priority", "priority_s", "evidence", "reason"]}


def coord_schema(names):
    return {"type": "object",
            "properties": {
                "mode": {"type": "string", "enum": MODES},
                "targets": {"type": "array", "maxItems": 3, "items": {"type": "string", "enum": names}},
                "evidence": {"type": "array", "maxItems": 3,
                             "items": {"type": "object", "properties": {"junction": {"type": "string", "enum": names},
                                                                         "queue": {"type": "integer", "minimum": 0}},
                                       "required": ["junction", "queue"]}},
                "reason": {"type": "string", "maxLength": 200}},
            "required": ["mode", "targets", "evidence", "reason"]}


class LLM:
    """Ollama chat client. With a JSON schema the server constrains decoding to it; if the server rejects
    schemas (older versions), the client falls back to plain JSON mode and records it."""
    def __init__(self, model, timeout=90, temperature=0.0):
        self.model, self.timeout, self.temperature = model, timeout, temperature
        self.calls, self.lat, self.schema_ok, self.fallbacks = 0, [], True, 0

    def _post(self, body):
        req = urllib.request.Request(LLM_URL + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["message"]["content"]

    def chat(self, system, user, num_predict=220, schema=None):
        body = {"model": self.model, "stream": False,
                "format": schema if (schema is not None and self.schema_ok) else "json",
                "options": {"temperature": self.temperature, "seed": 7, "num_predict": num_predict, "num_ctx": 4096},
                "keep_alive": "30m",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        t0 = time.time()
        try:
            txt = self._post(body)
        except urllib.error.HTTPError as e:
            if schema is not None and self.schema_ok and e.code in (400, 500):
                self.schema_ok = False; self.fallbacks += 1
                body["format"] = "json"
                try: txt = self._post(body)
                except Exception as e2: txt = json.dumps({"error": str(e2)[:120]})
            else:
                txt = json.dumps({"error": str(e)[:120]})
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


def inject_fault(dec, q, kind, rng):
    """Stress test: replace an agent's proposal by a faulty one.
    'harmful'  - plausible but bad: favours the phase with the SMALLEST non-zero queue and starves the busiest one,
                 citing true queue values, so it passes the evidence norms and can only be caught by the twin;
    'halluc'   - hallucinated: favours a random phase and cites invented queue values, so the verifier can catch it."""
    n = len(q)
    if n == 0: return dec
    if kind == "harmful":
        nz = [k for k in range(n) if q[k] > 0] or list(range(n))
        lo = min(nz, key=lambda k: q[k]); hi = max(range(n), key=lambda k: q[k])
        w = [1.0] * n; w[lo] = 2.0
        if hi != lo: w[hi] = 0.5
        return {"weights": w, "priority": None, "priority_s": 0,
                "evidence": [{"phase": lo, "queue": int(q[lo])}], "reason": "injected fault (harmful)"}
    k = rng.randrange(n); w = [0.5] * n; w[k] = 2.0
    return {"weights": w, "priority": None, "priority_s": 0,
            "evidence": [{"phase": k, "queue": int(q[k]) + 10 + rng.randrange(20)}], "reason": "injected fault (hallucinated)"}
