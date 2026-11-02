"""Analysis for version 2: means with 95 % confidence intervals over seeds, paired comparisons against actuated
control (paired t-test and exact sign-flip permutation test on per-seed differences), delay accounting that
includes unfinished vehicles and insertion delay, stress tests, twin selection, ablations, demand sweep and
MARL training cost.   python 05_analyse_v2.py <outputs_v2_dir> <fig_dir>"""
import os, sys, json, glob, itertools, collections, re, math
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as st

OUT, FIG = sys.argv[1:3]; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
S = pd.read_csv(os.path.join(OUT, "summary.csv"))
for c in ("fault_kind", "model"):
    if c not in S: S[c] = ""
S["fault"] = S.get("fault", 0).fillna(0); S["fault_kind"] = S["fault_kind"].fillna(""); S["model"] = S["model"].fillna("llama3.2:latest")
S["rid"] = S.scenario + "_" + S.controller + "_s" + S.seed.astype(str) + "_x" + S.scale.map(lambda v: f"{v:g}") + \
    S.apply(lambda r: f"_f{r.fault_kind}{r.fault:g}" if r.fault > 0 else "", axis=1) + S.model.map(lambda m: "" if str(m).startswith("llama3.2") else "_" + str(m))
S = S.drop_duplicates("rid", keep="last")
S.to_csv(os.path.join(OUT, "summary_clean.csv"), index=False)
base = S[(S.fault == 0) & (S.model.astype(str).str.startswith("llama3.2"))]

SCN = [("peak", 0.9, "Average"), ("peak", 1.8, "Rush"), ("incident", 0.9, "Crash"), ("metro", 0.9, "Metro"), ("emergency", 0.9, "Ambulances")]
MAIN = [("fixed", "Fixed-time"), ("actuated", "Actuated"), ("delaybased", "Delay-based"), ("maxpressure", "Max-pressure"),
        ("marl120", "MARL (PPO, 120 s)"), ("marl30", "MARL (PPO, 30 s)"), ("rule_twin", "Rule + twin"),
        ("llm_naive", "LLM (unguarded)"), ("agentic", "Agentic (ours)")]
LAB = dict(MAIN)
def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 2: return np.nan
    return st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
def signflip_p(d):
    d = np.asarray(d, float); n = len(d)
    if n == 0: return np.nan
    obs = abs(d.mean()); cnt = 0
    for s in itertools.product([1, -1], repeat=n):
        cnt += abs((d * np.array(s)).mean()) >= obs - 1e-12
    return cnt / 2 ** n

rows = []
for sc, x, sl in SCN:
    g = base[(base.scenario == sc) & (abs(base.scale - x) < 1e-6)]
    act = g[g.controller == "actuated"].set_index("seed")
    for c, cl in MAIN:
        d = g[g.controller == c]
        if d.empty: continue
        r = {"scenario": sl, "controller": cl, "key": c, "n": len(d)}
        for m in ("mean_delay_s", "total_delay_s", "unfinished", "pending_end", "ev_wh_per_km", "bus_delay_s", "ambulance_travel_s", "llm_calls", "wall_s"):
            if m in d:
                r[m] = d[m].mean(); r[m + "_ci"] = ci(d[m])
        if c != "actuated" and not act.empty:
            dd = d.set_index("seed")
            common = dd.index.intersection(act.index)
            for m in ("mean_delay_s", "total_delay_s"):
                diff = (dd.loc[common, m] - act.loc[common, m]).values
                r[m + "_pct"] = 100 * diff.mean() / act.loc[common, m].mean() if len(common) else np.nan
                r[m + "_p_t"] = st.ttest_rel(dd.loc[common, m], act.loc[common, m]).pvalue if len(common) > 1 else np.nan
                r[m + "_p_perm"] = signflip_p(diff)
                r[m + "_wins"] = int((diff < 0).sum()); r[m + "_npair"] = len(common)
        rows.append(r)
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "results_v2.csv"), index=False)

def f1(v, d=1): return "--" if pd.isna(v) else (f"{v:.{d}f}" if abs(v) < 100 else f"{v:.0f}")
with open(os.path.join(OUT, "tab_main_v2.tex"), "w") as f:
    f.write("\\begin{table*}[t]\n\\centering\n\\caption{Results over five seeds (mean $\\pm$ 95\\,\\% confidence half-width). Total delay adds insertion delay to the time loss of every vehicle that departed after the warm-up, including vehicles still in the network at the end. $\\Delta$: paired change in total delay against actuated control; $p$: exact sign-flip permutation test on the per-seed differences; W: seeds in which the controller beat actuated control.}\n\\label{tab:main}\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n")
    f.write("\\begin{tabular}{@{}llrrrrrrr@{}}\n\\toprule\nScenario & Controller & Delay (s) & Total delay (s) & $\\Delta$ (\\%) & $p$ & W & Unserved & LLM calls\\\\\n\\midrule\n")
    for sl in T.scenario.unique():
        d = T[T.scenario == sl]
        for i, (_, r) in enumerate(d.iterrows()):
            dl = f"{f1(r.mean_delay_s)}$\\pm${f1(r.mean_delay_s_ci)}"
            td = f"{f1(r.total_delay_s)}$\\pm${f1(r.total_delay_s_ci)}" if "total_delay_s" in r and not pd.isna(r.total_delay_s) else "--"
            dp = "--" if r.key == "actuated" or pd.isna(r.get("total_delay_s_pct")) else f"{r.total_delay_s_pct:+.1f}"
            pp = "--" if r.key == "actuated" or pd.isna(r.get("total_delay_s_p_perm")) else f"{r.total_delay_s_p_perm:.2f}"
            w = "--" if r.key == "actuated" or pd.isna(r.get("total_delay_s_wins")) else f"{int(r.total_delay_s_wins)}/{int(r.total_delay_s_npair)}"
            f.write(f"{sl if i == 0 else ''} & {r.controller} & {dl} & {td} & {dp} & {pp} & {w} & {f1(r.unfinished, 0)} & {f1(r.llm_calls, 0)}\\\\\n")
        f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

# ---------------- stress tests, twin selection, ablations, schema, model, demand sweep: one long table
ext = []
def addrow(label, dsel, sc, x):
    d = dsel[(dsel.scenario == sc) & (abs(dsel.scale - x) < 1e-6)]
    if d.empty: return
    ext.append({"group": label[0], "variant": label[1], "scenario": f"{sc} x{x:g}", "n": len(d),
                "total_delay_s": d.total_delay_s.mean(), "ci": ci(d.total_delay_s), "unfinished": d.unfinished.mean(),
                "llm_calls": d.llm_calls.mean(), "verify_reject": d.verify_reject.mean(), "twin_rejected": d.twin_rejected.mean(),
                "faults": d.faults_injected.mean() if "faults_injected" in d else np.nan})
for kind in ("harmful", "halluc"):
    F = S[(S.fault > 0) & (S.fault_kind == kind)]
    for c in ("llm_naive", "agentic", "agentic_notwin", "agentic_noverify"):
        for sc, x in (("peak", 0.9), ("incident", 0.9)):
            addrow((f"fault:{kind}", c), F[F.controller == c], sc, x)
for c in ("agentic", "agentic_twinsel", "agentic_noschema", "agentic_notwin", "agentic_noverify", "agentic_nocoord", "agentic_nomemory", "rule_twin", "llm_naive", "actuated"):
    for sc, x in (("peak", 0.9), ("incident", 0.9), ("metro", 0.9)):
        addrow(("variant", c), base[(base.controller == c) & (base.seed <= 3)], sc, x)
Q = S[(S.fault == 0) & (~S.model.astype(str).str.startswith("llama3.2"))]
for sc, x in (("peak", 0.9), ("incident", 0.9)):
    addrow(("model:qwen2.5-7b", "agentic"), Q[Q.controller == "agentic"], sc, x)
for x in (0.6, 0.9, 1.2, 1.5, 1.8):
    for c in ("fixed", "actuated", "rule_twin", "marl120", "marl30", "agentic"):
        addrow(("sweep", c), base[(base.controller == c) & (base.seed <= 3)], "peak", x)
E = pd.DataFrame(ext); E.to_csv(os.path.join(OUT, "extended_v2.csv"), index=False)

# ---------------- agent audit (version 2)
aud = collections.defaultdict(collections.Counter)
for f in glob.glob(os.path.join(OUT, "runs", "*", "decisions.jsonl")):
    rid = os.path.basename(os.path.dirname(f))
    ctrl = rid.split("_s")[0].split("_", 1)[1] if "_" in rid else rid
    if "_f" in rid.split("_x")[-1] or "qwen" in rid: grp = "stress/model"
    else: grp = ctrl
    for l in open(f):
        d = json.loads(l)
        if d["agent"] == "twin":
            aud[grp]["twin"] += 1; aud[grp]["twin_ok"] += bool(d.get("accepted"))
            if "choice" in d: aud[grp]["choice_" + d["choice"]] += 1
        elif d["agent"] == "coordinator":
            aud[grp]["coord"] += 1; aud[grp]["coord_ok"] += bool(d["accepted"])
        else:
            aud[grp]["junction"] += 1; aud[grp]["junction_ok"] += bool(d["accepted"])
            for w in d.get("why", []): aud[grp]["why_" + re.sub(r"_p\d+$", "", w)] += 1
json.dump({k: dict(v) for k, v in aud.items()}, open(os.path.join(OUT, "audit_v2.json"), "w"), indent=1)

# ---------------- MARL training cost
P = os.path.join(os.path.dirname(os.path.abspath(OUT)), "policies")
meta = {}
for tag in ("marl120", "marl30"):
    for cand in (os.path.join(OUT, "..", "policies", f"{tag}_meta.json"), os.path.join(OUT, "policies", f"{tag}_meta.json")):
        if os.path.exists(cand): meta[tag] = json.load(open(cand)); break
json.dump(meta, open(os.path.join(OUT, "marl_meta.json"), "w"), indent=1)

# ---------------- figures
cols = {"fixed": "#8c8c8c", "actuated": "#3b6fb6", "delaybased": "#6aa2d8", "maxpressure": "#b0b0d8", "marl120": "#7d3c98",
        "marl30": "#b07cc6", "rule_twin": "#2e9e6a", "llm_naive": "#c0392b", "agentic": "#e07b39"}
fig, ax = plt.subplots(figsize=(7.16, 2.6))
order = ["marl120", "marl30", "rule_twin", "llm_naive", "agentic"]
yt = []
for i, (sc, x, sl) in enumerate(SCN):
    g = base[(base.scenario == sc) & (abs(base.scale - x) < 1e-6)]
    a = g[g.controller == "actuated"].set_index("seed").total_delay_s
    for k, c in enumerate(order):
        b = g[g.controller == c].set_index("seed").total_delay_s
        cm = b.index.intersection(a.index)
        if not len(cm): continue
        p = 100 * (b[cm] - a[cm]) / a[cm]
        xx = i + (k - 2) * 0.15
        ax.scatter([xx] * len(p), p, s=9, color=cols[c], alpha=0.75, zorder=3, label=LAB[c] if i == 0 else None)
        ax.plot([xx - 0.06, xx + 0.06], [p.mean()] * 2, color=cols[c], lw=2.2, zorder=4)
ax.axhline(0, color="#555", lw=0.8); ax.set_xticks(range(len(SCN))); ax.set_xticklabels([s[2] for s in SCN])
ax.set_ylabel("Change in total delay vs.\nactuated control (%)"); ax.legend(ncol=5, fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.17))
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_paired_v2.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_paired_v2.png"), dpi=200, bbox_inches="tight")

if not E.empty:
    sw = E[E.group == "sweep"]
    if not sw.empty:
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        for c in ("fixed", "actuated", "rule_twin", "marl120", "marl30", "agentic"):
            d = sw[sw.variant == c]
            if d.empty: continue
            xs = [float(s.split("x")[1]) for s in d.scenario]
            ax.errorbar(xs, d.total_delay_s, yerr=d.ci, color=cols[c], marker="o", ms=3, lw=1, capsize=2, label=LAB[c])
        ax.set_xlabel("Demand scale (0.9 = average, 1.8 = rush)"); ax.set_ylabel("Total delay (s)"); ax.legend(fontsize=6, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_sweep.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_sweep.png"), dpi=200, bbox_inches="tight")
print(T[["scenario", "controller", "n", "mean_delay_s", "total_delay_s", "total_delay_s_pct", "total_delay_s_p_perm", "unfinished"]].round(3).to_string())
print(E.round(2).to_string() if not E.empty else "no extended")
