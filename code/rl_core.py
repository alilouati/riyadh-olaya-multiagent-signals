"""Shared pieces of the multi-agent reinforcement-learning baseline (parameter-shared PPO).
Each of the 31 junctions is an agent that observes its own approaches and acts on the SAME bounded action space as
the LLM agents: every DT seconds it chooses to keep all weights at 1, or to favour one phase (weight 2, others 0.75).
All agents share one policy network (parameter sharing), the usual way to scale independent PPO to many junctions."""
import json, math
import numpy as np

MAXP = 3                     # junctions have 1-3 green phases
FEAT = 6                     # per-phase features
N_ACT = MAXP + 1             # 0 = keep all weights at 1; k = favour phase k-1
OBS_DIM = MAXP * FEAT + 3    # + event flags (crash, metro, ambulance)


def action_weights(a, n):
    if a == 0 or a > n:
        return [1.0] * n
    w = [0.75] * n; w[a - 1] = 2.0
    return w


def action_mask(n):
    return np.array([1.0] + [1.0 if k < n else 0.0 for k in range(MAXP)], dtype=np.float32)


def observe(j, tc, cache, spill, events):
    """Numeric observation of junction j: for each phase (padded to MAXP) queue/20, vehicles on approach/20,
    longest wait/120, downstream spillback, is-current-green, exists; then event flags."""
    q = j.queues(cache)
    x = np.zeros(OBS_DIM, dtype=np.float32)
    for k in range(min(j.n, MAXP)):
        lanes = j.in_lanes[k]
        veh = sum(tc.lane.getLastStepVehicleNumber(l) for l in lanes)
        wait = max([tc.lane.getWaitingTime(l) for l in lanes] or [0])
        b = k * FEAT
        x[b:b + FEAT] = [min(q[k], 60) / 20.0, min(veh, 60) / 20.0, min(wait, 300) / 120.0,
                         1.0 if spill.get((j.id, k)) else 0.0, 1.0 if j.cur == k else 0.0, 1.0]
    e = " ".join(events)
    x[MAXP * FEAT:] = [1.0 if "crash" in e else 0.0, 1.0 if "Metro" in e else 0.0, 1.0 if "mbulance" in e else 0.0]
    return x


class NumpyPolicy:
    """Forward pass of the trained actor (2 hidden layers, tanh) without torch, for evaluation runs."""
    def __init__(self, path):
        P = json.load(open(path))
        self.W = [np.array(w, dtype=np.float32) for w in P["W"]]
        self.b = [np.array(b, dtype=np.float32) for b in P["b"]]
        self.meta = P.get("meta", {})

    def act(self, x, mask, greedy=True, rng=None):
        h = x
        for i in range(len(self.W) - 1):
            h = np.tanh(h @ self.W[i] + self.b[i])
        logits = h @ self.W[-1] + self.b[-1]
        logits = np.where(mask > 0, logits, -1e9)
        if greedy:
            return int(np.argmax(logits))
        p = np.exp(logits - logits.max()); p /= p.sum()
        return int((rng or np.random).choice(len(p), p=p))
