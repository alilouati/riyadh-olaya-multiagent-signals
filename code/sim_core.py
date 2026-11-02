"""Signal execution layer shared by all adaptive controllers.

Junction: generic signal controller for one SUMO traffic light, built from the green phases of its
netconvert program. It implements max-pressure stage selection with a deterministic safety shield
(min/max green, yellow + all-red clearance, starvation limit) and exposes bounded "plan parameters"
(phase weights, per-phase max green, priority request) that higher-level agents may set.
All TraCI calls go through `tc` so the same code drives the live simulation and the digital twin."""
import math
from common import YELLOW_S, ALL_RED_S, MIN_GREEN_S, MAX_GREEN_S, MAX_RED_S

DECIDE_EVERY = 5


class Junction:
    def __init__(self, tc, tls_id, name="", net=None):
        self.tc, self.id, self.name = tc, tls_id, name or tls_id
        links = tc.trafficlight.getControlledLinks(tls_id)
        self.links = [(l[0][0], l[0][1]) if l else (None, None) for l in links]
        logic = tc.trafficlight.getAllProgramLogics(tls_id)[0]
        greens = []
        for ph in logic.phases:     # main stages only: skip yellow/red and short intermediate (e.g. 6-8 s left) phases
            s = ph.state
            if "y" in s or not any(c in "Gg" for c in s) or ph.duration < 10:
                continue
            if s not in greens:
                greens.append(s)
        self.green_states = greens
        self.phase_links = [{i for i, c in enumerate(s) if c in "Gg"} for s in greens]
        self.n = len(greens)
        self.in_lanes = [sorted({self.links[i][0] for i in pl if self.links[i][0]}) for pl in self.phase_links]
        self.out_lanes = [sorted({self.links[i][1] for i in pl if self.links[i][1]}) for pl in self.phase_links]
        self.all_in = sorted({l for ls in self.in_lanes for l in ls})
        self.labels = [self._label(k, net) for k in range(self.n)]
        # plan parameters (set by agents, bounded by the shield)
        self.weights = [1.0] * self.n
        self.max_green = [MAX_GREEN_S] * self.n
        self.priority = None          # phase index requested for priority (bus / emergency / flush)
        self.priority_until = -1
        # execution state
        self.cur, self.stage, self.t_stage, self.next = 0, "G", 0.0, None
        self.last_green_end = [0.0] * self.n
        self.switches = 0
        self.shield_events = 0
        self._apply(self.green_states[0])

    # ----------------------------------------------------------------- helpers
    def _label(self, k, net):
        parts = {}
        for i in sorted(self.phase_links[k]):
            inl, outl = self.links[i]
            if not inl:
                continue
            e = inl.rsplit("_", 1)[0]
            nm = e
            if net is not None:
                try:
                    ed = net.getEdge(e)
                    nm = ed.getName() or e
                    (x1, y1), (x2, y2) = ed.getShape()[-2], ed.getShape()[-1]
                    ang = (math.degrees(math.atan2(x2 - x1, y2 - y1)) + 360) % 360
                    nm += " " + ["NB", "EB", "SB", "WB"][int(((ang + 45) % 360) // 90)]
                except Exception:
                    pass
            parts[nm] = parts.get(nm, 0) + 1
        return "; ".join(sorted(parts))[:110] or f"phase {k}"

    def _apply(self, state):
        self.tc.trafficlight.setRedYellowGreenState(self.id, state)

    def _transition(self, frm, to, kind):
        a, b = self.green_states[frm], self.green_states[to]
        out = []
        for ca, cb in zip(a, b):
            if ca in "Gg" and cb in "Gg":
                out.append(ca)
            elif ca in "Gg":
                out.append("y" if kind == "Y" else "r")
            else:
                out.append("r")
        return "".join(out)

    def lane_halt(self, cache):
        for l in self.all_in:
            if l not in cache:
                cache[l] = self.tc.lane.getLastStepHaltingNumber(l)
        for ls in self.out_lanes:
            for l in ls:
                if l not in cache:
                    cache[l] = self.tc.lane.getLastStepHaltingNumber(l)
        return cache

    def pressures(self, cache):
        self.lane_halt(cache)
        p = []
        for k in range(self.n):
            qin = sum(cache[l] for l in self.in_lanes[k])
            qout = sum(cache[l] for l in self.out_lanes[k]) / max(1, len(self.out_lanes[k])) * max(1, len(self.in_lanes[k]))
            p.append(qin - 0.5 * qout)
        return p

    def queues(self, cache):
        self.lane_halt(cache)
        return [sum(cache[l] for l in self.in_lanes[k]) for k in range(self.n)]

    # ----------------------------------------------------------------- execution
    def step(self, now, cache):
        """advance one simulation second; returns True if a stage decision was taken"""
        self.t_stage += 1
        if self.stage == "Y" and self.t_stage >= YELLOW_S:
            self._apply(self._transition(self.cur, self.next, "R")); self.stage, self.t_stage = "R", 0
            return False
        if self.stage == "R" and self.t_stage >= ALL_RED_S:
            self.last_green_end[self.cur] = now
            self.cur, self.next = self.next, None
            self._apply(self.green_states[self.cur]); self.stage, self.t_stage = "G", 0
            self.switches += 1
            return False
        if self.stage != "G" or self.t_stage < MIN_GREEN_S or self.n < 2:
            return False
        if (self.t_stage - MIN_GREEN_S) % DECIDE_EVERY:
            return False
        q = self.queues(cache)
        target = self._choose(now, cache, q)
        if target is not None and target != self.cur:
            self.next = target
            self._apply(self._transition(self.cur, target, "Y")); self.stage, self.t_stage = "Y", 0
        return True

    def _choose(self, now, cache, q):
        # shield 1: starvation -- a phase with waiting vehicles red for longer than MAX_RED_S is served next
        starving = [k for k in range(self.n) if k != self.cur and q[k] >= 3 and now - self.last_green_end[k] > MAX_RED_S]
        if starving:
            self.shield_events += 1
            return max(starving, key=lambda k: now - self.last_green_end[k])
        # priority request from an agent (bounded in time)
        if self.priority is not None and now <= self.priority_until:
            if self.priority != self.cur:
                return self.priority
            return None if self.t_stage < self.max_green[self.cur] + 20 else self._mp(cache, exclude_cur=True)
        # shield 2: max green
        if self.t_stage >= min(max(self.max_green[self.cur], 20), 90):
            if any(q[k] > 0 for k in range(self.n) if k != self.cur):
                return self._mp(cache, exclude_cur=True)
            return None
        if q[self.cur] > 0 and self.t_stage < self.max_green[self.cur]:
            return None
        best = self._mp(cache)
        if best == self.cur:
            return None
        p = self.pressures(cache)
        w = [max(0.25, min(3.0, x)) for x in self.weights]
        return best if w[best] * p[best] > w[self.cur] * p[self.cur] + 2 else None

    def _mp(self, cache, exclude_cur=False):
        p = self.pressures(cache)
        w = [max(0.25, min(3.0, x)) for x in self.weights]
        ks = [k for k in range(self.n) if not (exclude_cur and k == self.cur)]
        return max(ks, key=lambda k: w[k] * p[k])

    # ----------------------------------------------------------------- state copy (digital twin)
    def snapshot(self):
        return dict(cur=self.cur, stage=self.stage, t_stage=self.t_stage, next=self.next,
                    last_green_end=list(self.last_green_end), weights=list(self.weights),
                    max_green=list(self.max_green), priority=self.priority, priority_until=self.priority_until)

    def restore(self, s, apply=True):
        for k, v in s.items():
            setattr(self, k, list(v) if isinstance(v, list) else v)
        if apply:
            if self.stage == "G":
                self._apply(self.green_states[self.cur])
            else:
                self._apply(self._transition(self.cur, self.next, self.stage))

    def set_plan(self, weights=None, max_green=None, priority=None, until=None):
        if weights is not None:
            self.weights = [max(0.25, min(3.0, float(w))) for w in weights]
        if max_green is not None:
            self.max_green = [int(max(20, min(90, g))) for g in max_green]
        if priority is not None:
            self.priority, self.priority_until = priority, until


class ActJunction:
    """Agent interface on top of SUMO's gap-based actuated program (execution + safety layer).
    Agents may only rescale each green phase's maximum duration within bounds and request a time-limited
    priority phase; yellow/all-red clearance and minimum greens come from the unmodified program, so every
    plan an agent sets is safe by construction."""
    MULT_MIN, MULT_MAX, MAXDUR_CAP = 0.5, 2.0, 120.0

    def __init__(self, tc, tls_id, name="", net=None):
        self.tc, self.id, self.name = tc, tls_id, name or tls_id
        links = tc.trafficlight.getControlledLinks(tls_id)
        self.links = [(l[0][0], l[0][1]) if l else (None, None) for l in links]
        self.base = tc.trafficlight.getAllProgramLogics(tls_id)[0]
        self.gph = [i for i, ph in enumerate(self.base.phases)
                    if "y" not in ph.state and any(c in "Gg" for c in ph.state) and ph.duration >= 4]
        self.n = len(self.gph)
        self.phase_links = [{i for i, c in enumerate(self.base.phases[p].state) if c in "Gg"} for p in self.gph]
        self.in_lanes = [sorted({self.links[i][0] for i in pl if self.links[i][0]}) for pl in self.phase_links]
        self.out_lanes = [sorted({self.links[i][1] for i in pl if self.links[i][1]}) for pl in self.phase_links]
        self.all_in = sorted({l for ls in self.in_lanes for l in ls})
        self.base_min = [float(self.base.phases[p].minDur) for p in self.gph]
        self.base_max = [float(self.base.phases[p].maxDur) for p in self.gph]
        self.labels = [Junction._label(self, k, net) for k in range(self.n)]
        self.weights = [1.0] * self.n
        self.priority, self.priority_until = None, -1
        self.max_green = list(self.base_max)
        self.switches = self.shield_events = 0
        self.cur = 0

    def lane_halt(self, cache):
        return Junction.lane_halt(self, cache)

    def queues(self, cache):
        self.lane_halt(cache)
        return [sum(cache[l] for l in self.in_lanes[k]) for k in range(self.n)]

    def pressures(self, cache):
        return Junction.pressures(self, cache)

    def plan_logic(self, weights, priority=None):
        import copy
        lg = copy.deepcopy(self.base)
        for k, p in enumerate(self.gph):
            w = max(self.MULT_MIN, min(self.MULT_MAX, float(weights[k])))
            mx = max(self.base_min[k] + 1, min(self.MAXDUR_CAP, self.base_max[k] * w))
            if priority is not None:
                mx = max(self.base_max[k] * 1.5, 45.0) if k == priority else self.base_min[k] + 1
            ph = lg.phases[p]
            ph.maxDur = mx
            ph.duration = min(max(ph.duration, ph.minDur), mx)
        return lg

    def apply(self, weights, priority=None):
        cur = self.tc.trafficlight.getPhase(self.id)
        self.tc.trafficlight.setProgramLogic(self.id, self.plan_logic(weights, priority))
        if self.tc.trafficlight.getPhase(self.id) != cur:
            self.tc.trafficlight.setPhase(self.id, cur)

    def set_plan(self, weights=None, max_green=None, priority=None, until=None):
        if weights is not None:
            self.weights = [max(self.MULT_MIN, min(self.MULT_MAX, float(w))) for w in weights][:self.n]
        if max_green is not None and weights is None:   # agent max greens mapped onto weights
            self.weights = [max(self.MULT_MIN, min(self.MULT_MAX, float(g) / max(1.0, self.base_max[k])))
                            for k, g in enumerate(max_green[:self.n])]
        if priority is not None:
            self.priority, self.priority_until = priority, until
        self.apply(self.weights, self.priority)

    def step(self, now, cache):
        if self.priority is not None and now > self.priority_until:
            self.priority = None
            self.apply(self.weights, None)
        p = self.tc.trafficlight.getPhase(self.id)
        if p in self.gph:
            self.cur = self.gph.index(p)
        return False

    @property
    def t_stage(self):
        return self.tc.trafficlight.getSpentDuration(self.id)

    def snapshot(self):
        return dict(weights=list(self.weights), priority=self.priority, priority_until=self.priority_until)

    def restore(self, s, apply=True):
        self.weights = list(s.get("weights", self.weights)); self.priority = s.get("priority")
        self.priority_until = s.get("priority_until", -1)
        if apply:
            self.apply(self.weights, self.priority)
