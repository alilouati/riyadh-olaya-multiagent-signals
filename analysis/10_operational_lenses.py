"""Operational evaluation lenses (risk, incident resilience, network loading/unloading, breakdown, supervisory workload).
Uses only the existing runs. Usage: python 10_operational_lenses.py <out_dir> <paper_dir> <net.xml> <tls_map.json>"""
import sys, os, json, glob, math, collections
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT, PAP, NET, TMAP = sys.argv[1:5]
R = os.path.join(OUT, "runs"); FIG = os.path.join(PAP, "fig"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
C = {"actuated": ("Actuated", "#333333"), "marl120": ("MARL-120", "#e6550d"), "marl30": ("MARL-30", "#fdae6b"),
     "rule_twin": ("Rule agents", "#31a354"), "agentic": ("LLM agents", "#08519c")}
MAC = []
def mac(k, v): MAC.append(f"\\newcommand{{\\{k}}}{{{v}}}")
TAG = {"actuated": "Act", "marl120": "MaA", "marl30": "MaB", "rule_twin": "Rule", "agentic": "Ag"}

# ---------- load runs ----------
rows, TS = [], {}
for d in glob.glob(os.path.join(R, "*")):
    p = os.path.join(d, "summary.json")
    if not os.path.exists(p): continue
    s = json.load(open(p))
    if s.get("fault") or "qwen" in str(s.get("model")) or s["controller"] not in C: continue
    k = (s["scenario"], s["controller"], int(s["seed"]), float(s["scale"]))
    s["run"] = d; rows.append(s)
    t = os.path.join(d, "timeseries.csv")
    if os.path.exists(t): TS[k] = pd.read_csv(t)
D = pd.DataFrame(rows).sort_values("run").drop_duplicates(["scenario", "controller", "seed", "scale"], keep="last")
D["unserved"] = D.unfinished + D.pending_end.fillna(0)

# ---------- A. risk profile of paired change vs actuated ----------
base = D[D.controller == "actuated"].set_index(["scenario", "scale", "seed"])
P = []
for c in C:
    if c == "actuated": continue
    x = D[D.controller == c].set_index(["scenario", "scale", "seed"])
    for k in x.index.intersection(base.index):
        P.append((c, *k, 100 * (x.loc[k, "total_delay_s"] / base.loc[k, "total_delay_s"] - 1), x.loc[k, "unserved"] - base.loc[k, "unserved"]))
P = pd.DataFrame(P, columns=["ctrl", "scenario", "scale", "seed", "d", "du"])
P.to_csv(os.path.join(OUT, "paired_all_cells.csv"), index=False)
def cvar(v, a=0.9):
    v = np.sort(v); k = max(1, int(math.ceil((1 - a) * len(v)))); return v[-k:].mean()
risk = []
for c in C:
    if c == "actuated": continue
    v = P[P.ctrl == c].d.values
    risk.append((c, len(v), v.mean(), np.median(v), 100 * (v < 0).mean(), 100 * (v > 10).mean(), 100 * (v > 25).mean(), cvar(v), v.max()))
RK = pd.DataFrame(risk, columns=["c", "n", "mean", "med", "pwin", "p10", "p25", "cvar", "max"])
with open(os.path.join(PAP, "tab_risk.tex"), "w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Risk profile of the change in total delay per vehicle relative to actuated control, pooled over all paired runs (same scenario, demand and seed). CVaR$_{0.9}$: mean of the worst 10\\,\\% of changes.}\n\\label{tab:risk}\n\\small\n\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\nController & $n$ & Mean & Median & $P(\\Delta<0)$ & $P(\\Delta>10\\%)$ & $P(\\Delta>25\\%)$ & CVaR$_{0.9}$ & Worst\\\\\n\\midrule\n")
    for r in RK.itertuples():
        f.write(f"{C[r.c][0]} & {r.n} & {r.mean:+.1f} & {r.med:+.1f} & {r.pwin:.0f}\\,\\% & {r.p10:.0f}\\,\\% & {r.p25:.0f}\\,\\% & {r.cvar:+.1f} & {r.max:+.0f}\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\par\\smallskip\\footnotesize Changes in \\%. Cells: average, rush, crash, metro surge, ambulance scenarios and demand sweep 0.6--1.8.\n\\end{table}\n")
for r in RK.itertuples():
    t = TAG[r.c]
    mac("rkN" + t, r.n); mac("rkMean" + t, f"{r.mean:+.1f}"); mac("rkMed" + t, f"{r.med:+.1f}"); mac("rkWin" + t, f"{r.pwin:.0f}")
    mac("rkTen" + t, f"{r.p10:.0f}"); mac("rkTwf" + t, f"{r.p25:.0f}"); mac("rkCvar" + t, f"{r.cvar:+.1f}"); mac("rkMax" + t, f"{r.max:+.0f}")
# regret: change relative to the best controller in each cell
cells = D.set_index(["scenario", "scale", "seed", "controller"]).total_delay_s.unstack()
cells = cells.dropna(subset=list(C))
reg = (cells.div(cells.min(axis=1), axis=0) - 1) * 100
mac("regN", len(cells))
for c in C:
    mac("regMed" + TAG[c], f"{reg[c].median():.1f}"); mac("regMax" + TAG[c], f"{reg[c].max():.0f}"); mac("best" + TAG[c], f"{(reg[c] == 0).sum()}")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for c in C:
    if c == "actuated": continue
    v = np.sort(P[P.ctrl == c].d.values); ax[0].step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=C[c][1], lw=1.3, label=C[c][0])
ax[0].axvline(0, color="grey", lw=0.6, ls=":"); ax[0].set_xscale("symlog", linthresh=20)
ax[0].set_xlabel("Change in total delay vs actuated (%)"); ax[0].set_ylabel("Cumulative share of paired runs"); ax[0].legend(frameon=False, fontsize=7)
ax[0].set_title("(a) Distribution of paired changes", fontsize=8)
xs = np.arange(len(C))
for i, c in enumerate(C):
    v = reg[c].values
    ax[1].boxplot(v, positions=[i], widths=0.5, showfliers=True, flierprops=dict(ms=2), medianprops=dict(color=C[c][1], lw=1.5))
ax[1].set_xticks(xs); ax[1].set_xticklabels([C[c][0] for c in C], rotation=20, fontsize=7); ax[1].set_yscale("symlog", linthresh=10); ax[1].set_ylim(bottom=0)
ax[1].set_ylabel("Regret vs best controller in cell (%)"); ax[1].set_title(f"(b) Regret over {len(cells)} common cells", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_risk.pdf")); plt.close(fig)

# ---------- B. incident resilience (crash minus no-crash, same seed and controller) ----------
res = []; curves = collections.defaultdict(list)
for c in C:
    for s in range(1, 11):
        a, b = TS.get(("incident", c, s, 0.9)), TS.get(("peak", c, s, 0.9))
        if a is None or b is None: continue
        m = a.merge(b, on="time", suffixes=("_c", "_a"))
        e = (m.halting_agent_area_c - m.halting_agent_area_a).values.astype(float); t = m.time.values / 60
        sm = pd.Series(e).rolling(5, center=True, min_periods=1).mean().values
        win = (t >= 25)
        loss = sm[win].clip(min=0).sum()                 # vehicle-minutes of excess halting
        peak = sm[(t >= 25) & (t <= 45)].max()
        after = np.where((t >= 40) & (sm <= max(2.0, 0.1 * peak)))[0]
        rec = t[after[0]] - 40 if len(after) else 35.0
        res.append((c, s, loss, peak, rec, len(after) == 0)); curves[c].append(sm)
RS = pd.DataFrame(res, columns=["c", "seed", "loss", "peak", "rec", "cens"])
RS.to_csv(os.path.join(OUT, "incident_resilience_crash.csv"), index=False)
for c in C:
    x = RS[RS.c == c]; t = TAG[c]
    mac("resLoss" + t, f"{x.loss.mean():.0f}"); mac("resLossMed" + t, f"{x.loss.median():.0f}"); mac("resPeak" + t, f"{x.peak.mean():.0f}")
    mac("resRec" + t, f"{x.rec.median():.0f}"); mac("resCens" + t, f"{int(x.cens.sum())}"); mac("resN" + t, len(x))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
tt = TS[("incident", "actuated", 1, 0.9)].time.values / 60
for c in C:
    M = np.array([v[:len(tt)] for v in curves[c] if len(v) >= len(tt)])
    ax[0].plot(tt[:M.shape[1]], np.median(M, axis=0), color=C[c][1], lw=1.3, label=C[c][0])
ax[0].axvspan(25, 40, color="#fdd0a2", alpha=0.5, lw=0); ax[0].axhline(0, color="grey", lw=0.5)
ax[0].set_xlabel("Simulation time (min)"); ax[0].set_ylabel("Excess halting vehicles (median)"); ax[0].legend(frameon=False, fontsize=6.5)
ax[0].set_title("(a) Crash impact relative to the same seed without crash", fontsize=8)
for i, c in enumerate(C):
    v = RS[RS.c == c].loss.values
    ax[1].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v, s=9, color=C[c][1])
    ax[1].hlines(np.median(v), i - 0.25, i + 0.25, color="black", lw=1.2)
ax[1].set_xticks(range(len(C))); ax[1].set_xticklabels([C[c][0] for c in C], rotation=20, fontsize=7)
ax[1].set_ylabel("Resilience loss (vehicle-min)"); ax[1].set_yscale("symlog", linthresh=100)
ax[1].set_title("(b) Resilience loss per seed (bar: median)", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_resilience.pdf")); plt.close(fig)

# ---------- C. network loading and unloading (accumulation vs outflow) ----------
mfd = []
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
for j, sc in enumerate([0.9, 1.5, 1.8]):
    for c in C:
        A = [TS[k] for k in TS if k[0] == "peak" and k[1] == c and k[3] == sc and k[2] <= 3]
        if not A: continue
        n = np.mean([a.vehicles.values[:75] for a in A], axis=0); q = np.mean([np.diff(np.r_[0, a.arrived_cum.values[:75]]) for a in A], axis=0)
        q5 = pd.Series(q).rolling(5, center=True, min_periods=1).mean().values; t = np.arange(1, len(n) + 1)
        ax[j].plot(n, q5, color=C[c][1], lw=1.1, label=C[c][0] if j == 0 else None)
        ax[j].plot(n[59], q5[59], "o", ms=2.5, color=C[c][1])
        for a in A:
            nn = a.vehicles.values; tt2 = a.time.values / 60; pk = nn.max()
            load = np.diff(np.r_[0, a.arrived_cum.values])
            qmax = pd.Series(load).rolling(5, min_periods=1).mean().values[(tt2 <= 60)].max()
            qun = load[(tt2 > 60) & (tt2 <= 70)].mean()
            mfd.append((sc, c, pk, nn[-1], 100 * nn[-1] / pk, qmax, qun))
    ax[j].set_title(f"Demand {sc:g}$\\times$", fontsize=8); ax[j].set_xlabel("Vehicles in network")
ax[0].set_ylabel("Outflow (veh/min, 5-min mean)"); ax[0].legend(frameon=False, fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_mfd.pdf")); plt.close(fig)
MF = pd.DataFrame(mfd, columns=["scale", "c", "peak", "resid", "resid_pct", "qmax", "qun"])
for c in C:
    x = MF[(MF.c == c) & (MF.scale == 1.8)]; t = TAG[c]
    mac("mfPeak" + t, f"{x.peak.mean():,.0f}"); mac("mfResid" + t, f"{x.resid.mean():,.0f}"); mac("mfResidPct" + t, f"{x.resid_pct.mean():.0f}")
    mac("mfQmax" + t, f"{x.qmax.mean():.0f}"); mac("mfQun" + t, f"{x.qun.mean():.0f}")

# ---------- D. breakdown probability across demand ----------
BR = []
for c in C:
    for sc in sorted(D[D.scenario == "peak"].scale.unique()):
        x = D[(D.scenario == "peak") & (D.controller == c) & (D.scale == sc)]
        if len(x) == 0: continue
        BR.append((c, sc, len(x), int((x.unserved > 100).sum()), x.total_delay_s.median(), x.total_delay_s.min(), x.total_delay_s.max()))
BR = pd.DataFrame(BR, columns=["c", "scale", "n", "brk", "med", "lo", "hi"])
BR.to_csv(os.path.join(OUT, "breakdown.csv"), index=False)
with open(os.path.join(PAP, "tab_breakdown.tex"), "w") as f:
    sc = sorted(BR.scale.unique())
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Breakdown frequency across demand: runs that ended with more than 100 vehicles unserved (in the network or waiting to enter), out of the runs at each demand scale (average-demand profile).}\n\\label{tab:breakdown}\n\\small\n\\begin{tabular}{@{}l" + "r" * len(sc) + "@{}}\n\\toprule\nController & " + " & ".join(f"{s:g}$\\times$" for s in sc) + "\\\\\n\\midrule\n")
    for c in C:
        cells_ = []
        for s in sc:
            x = BR[(BR.c == c) & (BR.scale == s)]
            cells_.append(f"{int(x.brk.iloc[0])}/{int(x.n.iloc[0])}" if len(x) else "--")
        f.write(C[c][0] + " & " + " & ".join(cells_) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
for c in C:
    x = BR[(BR.c == c) & (BR.scale <= 1.2)]; mac("brkLow" + TAG[c], f"{int(x.brk.sum())}/{int(x.n.sum())}")
    x = BR[(BR.c == c) & (BR.scale >= 1.5)]; mac("brkHigh" + TAG[c], f"{int(x.brk.sum())}/{int(x.n.sum())}")

# ---------- E. supervisory workload and drift exposure (agent controllers) ----------
def load(p):
    for l in open(p):
        try: yield json.loads(l)
        except Exception: pass
WL = []; JD = collections.defaultdict(lambda: [0, 0]); JC = collections.Counter(); burst = collections.defaultdict(list)
for c in ("rule_twin", "agentic"):
    for sc in ("peak", "incident"):
        for s in range(1, 11):
            d = os.path.join(R, f"{sc}_{c}_s{s}_x0.9")
            k = (sc, c, s, 0.9)
            if not os.path.exists(os.path.join(d, "decisions.jsonl")) or k not in TS: continue
            sm = json.load(open(os.path.join(d, "summary.json")))
            if sm.get("fault"): continue
            ep = collections.defaultdict(dict); tw = {}
            for x in load(os.path.join(d, "decisions.jsonl")):
                if x.get("agent") == "twin": tw[x["t"]] = bool(x.get("accepted")); continue
                if x.get("agent") == "coordinator" or not x.get("accepted"): continue
                w = (x.get("proposal") or {}).get("weights")
                if w: ep[x["t"]][x["name"]] = tuple(round(v, 2) for v in w)
            cur = {}; changes = 0; epochs = sorted(set(ep) | set(tw)); dev = collections.Counter(); nep = 0
            for t in epochs:
                nchg = 0
                if tw.get(t, True):
                    for j, w in ep.get(t, {}).items():
                        if cur.get(j, tuple(1.0 for _ in w)) != w: nchg += 1; JC[(c, j)] += 1
                        cur[j] = w
                changes += nchg; nep += 1
                if nchg: burst[c].append(nchg)
                for j, w in cur.items():
                    JD[(c, j)][1] += 1
                    if any(abs(v - 1) > 1e-6 for v in w): JD[(c, j)][0] += 1; dev[j] += 1
            hours = (epochs[-1] - epochs[0] + 120) / 3600 if epochs else 1
            share = 100 * sum(dev.values()) / max(1, nep * 31)
            WL.append((c, sc, s, changes, changes / hours, 100 * sum(1 for t in epochs if any(True for _ in [0]) and tw.get(t, True) is False) / max(1, len(epochs)), share, nep))
WLd = pd.DataFrame(WL, columns=["c", "sc", "seed", "changes", "per_h", "withheld", "dev_share", "epochs"])
WLd.to_csv(os.path.join(OUT, "workload.csv"), index=False)
for c in ("rule_twin", "agentic"):
    x = WLd[WLd.c == c]; t = TAG[c]
    mac("wlPerH" + t, f"{x.per_h.mean():.0f}"); mac("wlPerHLo" + t, f"{x.per_h.min():.0f}"); mac("wlPerHHi" + t, f"{x.per_h.max():.0f}")
    mac("wlDev" + t, f"{x.dev_share.mean():.0f}"); mac("wlBurst" + t, f"{np.median(burst[c]):.0f}"); mac("wlBurstMax" + t, f"{max(burst[c])}")
    mac("wlPerJH" + t, f"{x.per_h.mean() / 31:.1f}")
# drift exposure vs outcome: correlation between deviation share and total delay change vs actuated
xx = WLd[WLd.c == "agentic"].merge(P[(P.ctrl == "agentic") & (P.scale == 0.9)].assign(sc=lambda z: z.scenario), on=["sc", "seed"])
rho = xx[["dev_share", "d"]].corr(method="spearman").iloc[0, 1]; mac("devRho", f"{rho:.2f}"); mac("devN", len(xx))
ten = xx[xx.seed == 10].dev_share.mean(); oth = xx[xx.seed != 10].dev_share.mean(); mac("devTen", f"{ten:.0f}"); mac("devOther", f"{oth:.0f}")

# map of per-junction deviation share (LLM agents) and plan changes
import xml.etree.ElementTree as ET
root = ET.parse(NET).getroot(); tmap = json.load(open(TMAP))
J = {j.get("id"): (float(j.get("x")), float(j.get("y"))) for j in root.findall("junction")}
def tcoord(t):
    if t in J: return J[t]
    ids = [k for k in J if k in t]; return J[ids[0]] if ids else None
nm = {}
for m in tmap:
    if m.get("tls") and tcoord(m["tls"]): nm[f"{m['main']} x {m['cross']}"] = tcoord(m["tls"])
EDGES = []
for e in root.findall("edge"):
    if e.get("function") == "internal": continue
    lanes = e.findall("lane")
    if not lanes: continue
    EDGES.append((np.array([[float(v) for v in p.split(",")] for p in lanes[len(lanes) // 2].get("shape").split()]), len(lanes)))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
for sh, nl in EDGES:
    for a in ax: a.plot(sh[:, 0], sh[:, 1], color="#cccccc", lw=0.2 + 0.2 * nl, zorder=1)
for i, c in enumerate(("rule_twin", "agentic")):
    xs, ys, vs, ss = [], [], [], []
    for (cc, j), (dv, tot) in JD.items():
        if cc != c or j not in nm: continue
        xs.append(nm[j][0]); ys.append(nm[j][1]); vs.append(100 * dv / max(1, tot)); ss.append(8 + 1.2 * JC[(c, j)] / 20)
    sc_ = ax[i].scatter(xs, ys, c=vs, s=ss, cmap="viridis", vmin=0, vmax=100, edgecolor="black", lw=0.3, zorder=3)
    ax[i].set_aspect("equal"); ax[i].set_xticks([]); ax[i].set_yticks([])
    for s_ in ax[i].spines.values(): s_.set_visible(False)
    ax[i].set_title(f"({'ab'[i]}) {C[c][0]}", fontsize=8)
    if "King Fahd Rd x Tahliah St" in nm and c == "agentic":
        x0, y0 = nm["King Fahd Rd x Tahliah St"]; ax[i].annotate("King Fahd Rd\n$\\times$ Tahliah St", (x0, y0), (x0 + 500, y0 - 600), fontsize=6, arrowprops=dict(arrowstyle="-", lw=0.5))
cb = fig.colorbar(sc_, ax=ax, shrink=0.7, pad=0.02); cb.set_label("Time with non-default plan (%)", fontsize=7)
fig.savefig(os.path.join(FIG, "fig_driftmap.pdf"), bbox_inches="tight"); plt.close(fig)
dv = {j: 100 * a / max(1, b) for (cc, j), (a, b) in JD.items() if cc == "agentic"}
top = sorted(dv.items(), key=lambda z: -z[1])[:3]; json.dump(top, open(os.path.join(OUT, "drift_top.json"), "w"))
mac("devJunMax", f"{top[0][1]:.0f}"); mac("devJunMin", f"{min(dv.values()):.0f}")
dvr = {j: 100 * a / max(1, b) for (cc, j), (a, b) in JD.items() if cc == "rule_twin"}
mac("devJunMaxRule", f"{max(dvr.values()):.0f}"); mac("devJunMinRule", f"{min(dvr.values()):.0f}")
mac("devSdAg", f"{np.std(list(dv.values())):.0f}"); mac("devSdRule", f"{np.std(list(dvr.values())):.0f}")

open(os.path.join(PAP, "numbers_lenses.tex"), "w").write("% generated by 10_operational_lenses.py\n" + "\n".join(MAC) + "\n")
print("\n".join(MAC)); print(RK.round(1).to_string()); print(BR.to_string()); print(top)

# ---------- F. resilience for both disruptions, per-scenario risk, per-seed appendix ----------
def resil(scen, t0, t1, seeds):
    out = []
    for c in C:
        for s in seeds:
            a, b = TS.get((scen, c, s, 0.9)), TS.get(("peak", c, s, 0.9))
            if a is None or b is None: continue
            m = a.merge(b, on="time", suffixes=("_c", "_a"))
            e = (m.halting_agent_area_c - m.halting_agent_area_a).values.astype(float); t = m.time.values / 60
            sm = pd.Series(e).rolling(5, center=True, min_periods=1).mean().values
            loss = sm[t >= t0].clip(min=0).sum(); peak = sm[(t >= t0) & (t <= t1 + 5)].max()
            after = np.where((t >= t1) & (sm <= max(2.0, 0.1 * peak)))[0]
            out.append((scen, c, s, loss, peak, t[after[0]] - t1 if len(after) else 75 - t1))
    return out
RR = pd.DataFrame(resil("incident", 25, 40, range(1, 11)) + resil("metro", 25, 45, range(1, 6)), columns=["scen", "c", "seed", "loss", "peak", "rec"])
RR.to_csv(os.path.join(OUT, "incident_resilience_crash_metro.csv"), index=False)
import itertools
def signflip(d):
    d = np.asarray(d); obs = abs(d.mean()); n = len(d); cnt = 0
    for sg in itertools.product([1, -1], repeat=n): cnt += abs((d * np.array(sg)).mean()) >= obs - 1e-9
    return cnt / 2 ** n
with open(os.path.join(PAP, "tab_resil.tex"), "w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Incident resilience for the two disruptions in the benchmark: the crash (two of three lanes of Olaya Street closed, minutes 25--40; ten seeds) and the metro-station surge (kerbside pick-ups at three stations, minutes 25--45; five seeds). Loss in vehicle-minutes of excess halting; peak in vehicles; recovery in minutes after the disruption ends (median; n.r.: not reached before the end of the run); W: seeds with larger loss than actuated control; $p$: exact sign-flip test on the paired loss difference.}\n\\label{tab:resil}\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{@{}lrrrrrrrrrr@{}}\n\\toprule\n& \\multicolumn{5}{c}{Crash} & \\multicolumn{5}{c}{Metro surge}\\\\\n\\cmidrule(lr){2-6}\\cmidrule(l){7-11}\nSupervisor & Loss & Peak & Recovery & W & $p$ & Loss & Peak & Recovery & W & $p$\\\\\n\\midrule\n")
    for c in C:
        cells_ = []
        for sc in ("incident", "metro"):
            x = RR[(RR.scen == sc) & (RR.c == c)].set_index("seed"); a = RR[(RR.scen == sc) & (RR.c == "actuated")].set_index("seed")
            cap = 35 if sc == "incident" else 30
            cells_ += [f"{x.loss.mean():.0f}", f"{x.peak.mean():.0f}", ("n.r." if x.rec.median() >= cap else f"{x.rec.median():.1f}")]
            if c == "actuated": cells_ += ["--", "--"]
            else:
                s_ = x.index.intersection(a.index); d = x.loss[s_] - a.loss[s_]
                cells_ += [f"{int((d > 0).sum())}/{len(d)}", f"{signflip(d.values):.2f}"]
                mac(("resM" if sc == "metro" else "resC") + "P" + TAG[c], f"{signflip(d.values):.2f}"); mac(("resM" if sc == "metro" else "resC") + "W" + TAG[c], f"{int((d > 0).sum())}/{len(d)}")
            mac(("resM" if sc == "metro" else "resC") + "L" + TAG[c], f"{x.loss.mean():.0f}"); mac(("resM" if sc == "metro" else "resC") + "R" + TAG[c], f"{x.rec.median():.1f}")
        f.write(C[c][0] + " & " + " & ".join(cells_) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
# per-scenario risk
fam = {("peak", 0.9): "Average", ("incident", 0.9): "Crash", ("metro", 0.9): "Metro surge", ("emergency", 0.9): "Ambulances", ("peak", 1.8): "Rush"}
with open(os.path.join(PAP, "tab_riskscen.tex"), "w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Risk lens by scenario: median and worst paired change in total delay relative to actuated control (\\%), and number of seeds with a change above +10\\,\\%. Demand-sweep cells at 0.6, 1.2 and 1.5 times are pooled as ``Sweep''.}\n\\label{tab:riskscen}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}l" + "r" * 12 + "@{}}\n\\toprule\n& \\multicolumn{3}{c}{MARL-120} & \\multicolumn{3}{c}{MARL-30} & \\multicolumn{3}{c}{Rule agents} & \\multicolumn{3}{c}{LLM agents}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-13}\nScenario & Med. & Worst & $>$10\\% & Med. & Worst & $>$10\\% & Med. & Worst & $>$10\\% & Med. & Worst & $>$10\\%\\\\\n\\midrule\n")
    P["fam"] = [fam.get((a, b), "Sweep") for a, b in zip(P.scenario, P.scale)]
    for fm in ["Average", "Crash", "Rush", "Metro surge", "Ambulances", "Sweep"]:
        cells_ = []
        for c in ["marl120", "marl30", "rule_twin", "agentic"]:
            v = P[(P.ctrl == c) & (P.fam == fm)].d
            cells_ += [f"{v.median():+.1f}", f"{v.max():+.0f}", f"{int((v > 10).sum())}/{len(v)}"]
        f.write(fm + " & " + " & ".join(cells_) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
# appendix: per-seed crash resilience loss
A_ = RR[RR.scen == "incident"].pivot(index="seed", columns="c", values="loss")
with open(os.path.join(PAP, "tab_appseed.tex"), "w") as f:
    f.write("\\begin{table}[h]\n\\centering\n\\caption{Crash resilience loss per seed (vehicle-minutes of excess halting from minute 25).}\n\\label{tab:appseed}\n\\footnotesize\n\\begin{tabular}{@{}r" + "r" * len(C) + "@{}}\n\\toprule\nSeed & " + " & ".join(C[c][0] for c in C) + "\\\\\n\\midrule\n")
    for s in A_.index:
        f.write(f"{s} & " + " & ".join(("--" if pd.isna(A_.loc[s, c]) else f"{A_.loc[s, c]:.0f}") for c in C) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
open(os.path.join(PAP, "numbers_lenses.tex"), "w").write("% generated by 10_operational_lenses.py\n" + "\n".join(MAC) + "\n")
print(open(os.path.join(PAP, "tab_resil.tex")).read()); print(open(os.path.join(PAP, "tab_riskscen.tex")).read())
