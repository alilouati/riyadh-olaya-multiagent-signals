"""Train the parameter-shared PPO baseline on the Olaya network.
Usage: rl_train.py <DT seconds> <episodes> [tag]
Training uses demand seeds 101-199 (never used for evaluation, which uses seeds 1-5) and a mix of scenarios.
Writes policies/marl<DT>.json (actor weights for evaluation), policies/marl<DT>_train.csv (learning curve) and
policies/marl<DT>_meta.json (training cost)."""
import os, sys, json, time, math, random, csv, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
home, b = find_sumo()
import traci, sumolib
import numpy as np
import torch, torch.nn as nn
from sim_core import ActJunction
import rl_core as R

DT = int(sys.argv[1]); EPISODES = int(sys.argv[2]); TAG = sys.argv[3] if len(sys.argv) > 3 else f"marl{DT}"
PD = os.path.join(ROOT, "policies"); os.makedirs(PD, exist_ok=True)
END_TRAIN = DEMAND_S + 600
SCEN = [("peak", 0.9), ("peak", 1.3), ("peak", 1.8), ("incident", 0.9), ("metro", 0.9), ("emergency", 0.9)]
torch.manual_seed(0); random.seed(DT); np.random.seed(0)   # distinct episode sequences for the two trainers

class AC(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(R.OBS_DIM, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, R.N_ACT))
        self.v = nn.Sequential(nn.Linear(R.OBS_DIM, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
    def dist(self, x, m):
        lg = self.pi(x).masked_fill(m == 0, -1e9)
        return torch.distributions.Categorical(logits=lg)

ac = AC(); opt = torch.optim.Adam(ac.parameters(), lr=3e-4)
GAMMA, LAM, CLIP, EPOCHS, MB, ENT = 0.98, 0.95, 0.2, 6, 512, 0.01

def export(path, meta):
    lin = [m for m in ac.pi if isinstance(m, nn.Linear)]
    json.dump({"W": [m.weight.detach().numpy().T.tolist() for m in lin], "b": [m.bias.detach().numpy().tolist() for m in lin],
               "meta": meta}, open(path, "w"))

tmap = json.load(open(os.path.join(SIM, "tls_map.json")))
names = {}
for m in tmap:
    if m["tls"]: names.setdefault(m["tls"], f'{m["main"]} x {m["cross"]}')
net_file = os.path.join(SIM, "olaya_actuated.net.xml")
net = sumolib.net.readNet(net_file)
olaya = [e for e in net.getEdges() if "Olaya" in (e.getName() or "") and e.getLaneNumber() >= 3]
sb = [e for e in olaya if e.getShape()[-1][1] < e.getShape()[0][1]]
cx, cy = net.convertLonLat2XY(46.6820, 24.7000)
inc_edge = min(sb or olaya, key=lambda e: min(math.hypot(px - cx, py - cy) for px, py in e.getShape()))

curve = open(os.path.join(PD, f"{TAG}_train.csv"), "w", newline=""); cw = csv.writer(curve)
cw.writerow(["episode", "scenario", "scale", "seed", "mean_reward", "mean_halting", "sim_wall_s", "update_wall_s", "transitions"])
t_start = time.time(); total_trans = 0
for ep in range(EPISODES):
    scen, scale = random.choice(SCEN); seed = random.randint(101, 199)
    rou = os.path.join(SIM, "routes", f"{'peak' if scen == 'incident' else scen}_s{seed}_x{scale:g}.rou.xml")
    lock = rou + ".lock"
    for attempt in range(8):                      # two trainers may need the same demand file: one builds it, the other waits
        if os.path.exists(rou) and not os.path.exists(lock): break
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL); os.close(fd)
        except FileExistsError:
            time.sleep(30); continue
        try:
            r = subprocess.run([sys.executable, os.path.join(ROOT, "02_demand.py"), str(scale), str(seed), "peak" if scen == "incident" else scen],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            os.remove(lock)
        if r.returncode == 0 and os.path.exists(rou): break
        time.sleep(5)
    if not os.path.exists(rou):
        print(f"skip ep {ep}: demand {rou} unavailable", flush=True); continue
    cmd = [b("sumo"), "-n", net_file, "-r", rou, "-a", os.path.join(SIM, "bus.add.xml"), "--seed", str(seed),
           "--time-to-teleport", "300", "--ignore-route-errors", "--no-step-log", "--no-warnings",
           "--waiting-time-memory", "900", "--device.rerouting.probability", "0.3", "--device.rerouting.period", "120",
           "--end", str(END_TRAIN)]
    traci.start(cmd, label=f"tr{ep}"); tc = traci.getConnection(f"tr{ep}")
    tls = [t for t in names if t in tc.trafficlight.getIDList()]
    J = {t: ActJunction(tc, t, names[t], net) for t in tls}
    traj = {t: {"x": [], "m": [], "a": [], "lp": [], "v": [], "r": []} for t in tls}
    acc_h = {t: 0.0 for t in tls}; acc_n = 0; hsum = 0.0; hn = 0
    t0 = time.time()
    for step in range(END_TRAIN):
        tc.simulationStep(); now = tc.simulation.getTime()
        if scen == "incident" and now == 1500:
            for i in range(2):
                vid = f"crash{i}"; tc.route.add(f"r_{vid}", [inc_edge.getID()])
                tc.vehicle.add(vid, f"r_{vid}", typeID="car", departPos=str(inc_edge.getLength() * 0.5), departLane=str(i))
                tc.vehicle.setStop(vid, inc_edge.getID(), pos=inc_edge.getLength() * 0.5 + 5, laneIndex=i, duration=900)
        cache = {}
        for j in J.values(): j.step(now, cache)
        if now % 10 == 0:
            for t, j in J.items():
                j.lane_halt(cache); acc_h[t] += sum(cache[l] for l in j.all_in)
            acc_n += 1
        if now % DT == 0 and WARMUP_S // 2 <= now < DEMAND_S + 300:
            net_h = sum(acc_h.values()) / max(1, acc_n)
            hsum += net_h; hn += 1
            ev = []
            if scen == "incident" and 1500 <= now < 2400: ev.append("crash")
            if scen == "metro" and 1500 <= now < 2700: ev.append("Metro")
            amb = {}
            if scen == "emergency":
                for v in tc.vehicle.getIDList():
                    if v.startswith("ambulance"):
                        for (tid, li, dist, st) in tc.vehicle.getNextTLS(v)[:3]: amb[tid] = True
            sp = {}
            for j in J.values():
                for k in range(j.n):
                    for l in j.out_lanes[k]:
                        if tc.lane.getLastStepOccupancy(l) > 0.6 and tc.lane.getLastStepMeanSpeed(l) < 2.0: sp[(j.id, k)] = True
            X, M = [], []
            for t, j in J.items():
                if traj[t]["x"]:   # reward of the previous decision: local halting plus a share of the network's
                    traj[t]["r"].append(-(acc_h[t] / max(1, acc_n)) / 10.0 - 0.5 * net_h / (10.0 * len(J)))
                X.append(R.observe(j, tc, cache, sp, ev + (["mbulance"] if amb.get(t) else [])))
                M.append(R.action_mask(min(j.n, R.MAXP)))
            with torch.no_grad():
                xt, mt = torch.tensor(np.array(X)), torch.tensor(np.array(M))
                d = ac.dist(xt, mt); a = d.sample(); lp = d.log_prob(a); v = ac.v(xt).squeeze(-1)
            for i, (t, j) in enumerate(J.items()):
                traj[t]["x"].append(X[i]); traj[t]["m"].append(M[i]); traj[t]["a"].append(int(a[i]))
                traj[t]["lp"].append(float(lp[i])); traj[t]["v"].append(float(v[i]))
                j.set_plan(weights=R.action_weights(int(a[i]), j.n))
            acc_h = {t: 0.0 for t in tls}; acc_n = 0
    for t in tls:                                   # terminal reward for the last decision
        if len(traj[t]["r"]) < len(traj[t]["x"]):
            traj[t]["r"].append(-(acc_h[t] / max(1, acc_n)) / 10.0)
    tc.close()
    sim_wall = time.time() - t0
    # ---------------- PPO update (GAE per junction trajectory, shared network)
    t1 = time.time()
    Xs, Ms, As, LPs, ADV, RET = [], [], [], [], [], []
    for t in tls:
        tr = traj[t]; n = len(tr["r"])
        if n == 0: continue
        vals = tr["v"] + [0.0]; adv = [0.0] * n; g = 0.0
        for i in reversed(range(n)):
            delta = tr["r"][i] + GAMMA * vals[i + 1] - vals[i]; g = delta + GAMMA * LAM * g; adv[i] = g
        Xs += tr["x"][:n]; Ms += tr["m"][:n]; As += tr["a"][:n]; LPs += tr["lp"][:n]
        ADV += adv; RET += [adv[i] + tr["v"][i] for i in range(n)]
    X = torch.tensor(np.array(Xs)); Mk = torch.tensor(np.array(Ms)); A_ = torch.tensor(As); LP0 = torch.tensor(LPs)
    ADVt = torch.tensor(ADV, dtype=torch.float32); RETt = torch.tensor(RET, dtype=torch.float32)
    ADVt = (ADVt - ADVt.mean()) / (ADVt.std() + 1e-8)
    N = len(As); total_trans += N
    for _ in range(EPOCHS):
        perm = torch.randperm(N)
        for s in range(0, N, MB):
            idx = perm[s:s + MB]
            d = ac.dist(X[idx], Mk[idx]); lp = d.log_prob(A_[idx]); ratio = torch.exp(lp - LP0[idx])
            l1 = ratio * ADVt[idx]; l2 = torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * ADVt[idx]
            vloss = ((ac.v(X[idx]).squeeze(-1) - RETt[idx]) ** 2).mean()
            loss = -torch.min(l1, l2).mean() + 0.5 * vloss - ENT * d.entropy().mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
    upd_wall = time.time() - t1
    mr = float(np.mean([r for t in tls for r in traj[t]["r"]])) if tls else 0.0
    cw.writerow([ep, scen, scale, seed, round(mr, 4), round(hsum / max(1, hn), 2), round(sim_wall, 1), round(upd_wall, 1), N]); curve.flush()
    meta = {"dt": DT, "episodes": ep + 1, "transitions": total_trans, "train_wall_s": round(time.time() - t_start, 1),
            "hidden": 64, "gamma": GAMMA, "lambda": LAM, "clip": CLIP, "lr": 3e-4, "epochs": EPOCHS, "minibatch": MB,
            "scenarios": SCEN, "train_seeds": "101-199"}
    if (ep + 1) % 10 == 0 or ep + 1 == EPISODES:
        export(os.path.join(PD, f"{TAG}.json"), meta)
        json.dump(meta, open(os.path.join(PD, f"{TAG}_meta.json"), "w"), indent=1)
    print(f"ep {ep} {scen} x{scale} s{seed} reward {mr:.3f} halting {hsum / max(1, hn):.1f} sim {sim_wall:.0f}s upd {upd_wall:.0f}s", flush=True)
curve.close()
