"""Evidence for the multi-agent-systems paper from outputs/ (version-1 agents):
 - ablation of each institutional mechanism over five seeds (paired with the full society on identical demand),
 - hierarchical vs centralised coordination,
 - runtime-monitor counts for the regimented norms (Propositions 1-2),
 - faithfulness of EXECUTED decisions recomputed from the logs (Proposition 3), with and without the verifier.
python 09_analyse_v1.py <outputs_dir> <fig_dir>"""
import os, sys, json, glob, re, math, itertools, collections
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as st
OUT, FIG = sys.argv[1:3]; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})

# summaries straight from the per-run JSON (includes the runtime monitor where present)
R = []
for f in glob.glob(os.path.join(OUT, "runs", "*", "summary.json")):
    rid = os.path.basename(os.path.dirname(f))
    if rid.endswith("_gui") or "_x0.5" in rid or "_x0.7" in rid or "_x1.1" in rid or "_x1.3" in rid or "_x1.5" in rid or "_x1.7" in rid or "_x2" in rid:
        continue
    d = json.load(open(f)); d["rid"] = rid; R.append(d)
S = pd.DataFrame(R)
def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else np.nan
def signflip(d):
    d = np.asarray(d, float); n = len(d)
    if n == 0: return np.nan
    o = abs(d.mean()); return sum(abs((d * np.array(s)).mean()) >= o - 1e-12 for s in itertools.product([1, -1], repeat=n)) / 2 ** n
def sel(sc, x, c):
    return S[(S.scenario == sc) & (abs(S.scale - x) < 1e-6) & (S.controller == c)].set_index("seed").sort_index()

NUM = {}
# ---------------- ablation, five seeds
AB = [("agentic", "Full society"), ("agentic_notwin", "without twin (consequence norm)"), ("agentic_noverify", "without verifier (enforced norms)"),
      ("agentic_notrigger", "without invocation policy"), ("agentic_nocoord", "without coordinator"), ("agentic_nomemory", "without memory"),
      ("rule_twin", "rule agents, full institution"), ("actuated", "no agents (actuated control)")]
rows = []
for sc, x, sl in (("peak", 0.9, "Average"), ("incident", 0.9, "Crash")):
    full = sel(sc, x, "agentic")
    for c, lab in AB:
        d = sel(sc, x, c)
        if d.empty: continue
        r = {"scenario": sl, "variant": lab, "key": c, "n": len(d), "delay": d.mean_delay_s.mean(), "delay_ci": ci(d.mean_delay_s),
             "unserved": d.unfinished.mean(), "calls": d.llm_calls.mean() if "llm_calls" in d else np.nan}
        if c != "agentic":
            cm = d.index.intersection(full.index)
            diff = (d.loc[cm, "mean_delay_s"] - full.loc[cm, "mean_delay_s"]).values
            r.update(diff=diff.mean() if len(diff) else np.nan, p=signflip(diff), worse=int((diff > 0).sum()), npair=len(cm))
        rows.append(r)
A = pd.DataFrame(rows); A.to_csv(os.path.join(OUT, "v1_ablation.csv"), index=False)
with open(os.path.join(OUT, "tab_ablation5.tex"), "w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Contribution of each institutional mechanism (five seeds, identical demand across rows). Delay: mean $\\pm$ 95\\,\\% confidence half-width. $\\Delta$: mean paired difference in delay against the full society; $p$: exact sign-flip permutation test; worse: seeds in which the variant had higher delay than the full society.}\n\\label{tab:ablation5}\n\\small\n\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\nScenario & Organisation & Delay (s) & $\\Delta$ (s) & $p$ & worse & Unserved & LLM calls\\\\\n\\midrule\n")
    for sl in A.scenario.unique():
        d = A[A.scenario == sl]
        for i, (_, r) in enumerate(d.iterrows()):
            dd = "--" if r.key == "agentic" or pd.isna(r.get("diff")) else f"{r['diff']:+.1f}"
            pp = "--" if r.key == "agentic" or pd.isna(r.get("p")) else f"{r['p']:.2f}"
            ww = "--" if r.key == "agentic" or pd.isna(r.get("worse")) else f"{int(r['worse'])}/{int(r['npair'])}"
            cl = "0" if r.key in ("rule_twin", "actuated") else f"{r.calls:.0f}"
            f.write(f"{sl if i == 0 else ''} & {r.variant} & {r.delay:.1f}$\\pm${r.delay_ci:.1f} & {dd} & {pp} & {ww} & {r.unserved:.0f} & {cl}\\\\\n")
        f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ---------------- hierarchical vs centralised: traffic and coordination behaviour
H = []
for sc, x, sl in (("peak", 0.9, "Average"), ("peak", 1.8, "Rush"), ("incident", 0.9, "Crash")):
    for c, lab in (("agentic", "Centralised"), ("agentic_hier", "Hierarchical")):
        d = sel(sc, x, c)
        if d.empty: continue
        acc = n = 0; lens = []; modes = collections.Counter(); ccalls = 0; j_acc = j_n = 0
        for s in d.index:
            p = os.path.join(OUT, "runs", f"{sc}_{c}_s{s}_x{x:g}", "decisions.jsonl")
            if not os.path.exists(p): continue
            for l in open(p):
                e = json.loads(l)
                if e["agent"] == "coordinator":
                    n += 1; acc += bool(e["accepted"]); lens.append(len(e["reply"])); ccalls += 1
                    m = re.search(r'"mode"\s*:\s*"([^"]+)"', e["reply"]); modes[(e.get("level", "central"), m.group(1) if m else "none")] += 1
                elif e["agent"] != "twin":
                    j_n += 1; j_acc += bool(e["accepted"])
        H.append({"scenario": sl, "org": lab, "n": len(d), "delay": d.mean_delay_s.mean(), "delay_ci": ci(d.mean_delay_s),
                  "unserved": d.unfinished.mean(), "calls": d.llm_calls.mean(), "coord_msgs": n / max(1, len(d)),
                  "coord_acc": 100 * acc / max(1, n), "reply_len": np.mean(lens) if lens else np.nan,
                  "junction_acc": 100 * j_acc / max(1, j_n), "modes": dict(modes)})
    c1, c2 = sel(sc, x, "agentic"), sel(sc, x, "agentic_hier")
    cm = c1.index.intersection(c2.index)
    if len(cm):
        diff = (c2.loc[cm, "mean_delay_s"] - c1.loc[cm, "mean_delay_s"]).values
        H[-1].update(diff=diff.mean(), p=signflip(diff), npair=len(cm), worse=int((diff > 0).sum()))
Hd = pd.DataFrame(H); Hd.to_csv(os.path.join(OUT, "v1_hier.csv"), index=False)
with open(os.path.join(OUT, "tab_hier.tex"), "w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Centralised versus hierarchical coordination (five seeds). Coordination messages and acceptance refer to all coordination agents; reply length in characters. $\\Delta$ and $p$: paired difference in delay (hierarchical minus centralised) and sign-flip test.}\n\\label{tab:hier}\n\\small\n\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{@{}llrrrrrrrr@{}}\n\\toprule\nScenario & Organisation & Delay (s) & $\\Delta$ & $p$ & Unserved & LLM calls & Coord.\\ msgs & Accepted (\\%) & Reply len.\\\\\n\\midrule\n")
    for sl in Hd.scenario.unique():
        d = Hd[Hd.scenario == sl]
        for i, (_, r) in enumerate(d.iterrows()):
            dd = f"{r['diff']:+.1f}" if r.org == "Hierarchical" and not pd.isna(r.get("diff")) else "--"
            pp = f"{r['p']:.2f}" if r.org == "Hierarchical" and not pd.isna(r.get("p")) else "--"
            f.write(f"{sl if i == 0 else ''} & {r.org} & {r.delay:.1f}$\\pm${r.delay_ci:.1f} & {dd} & {pp} & {r.unserved:.0f} & {r.calls:.0f} & {r.coord_msgs:.0f} & {r.coord_acc:.0f} & {r.reply_len:.0f}\\\\\n")
        f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ---------------- runtime monitor (Propositions 1-2)
mon = S[[c for c in S.columns if c.startswith("mon_")] + ["controller"]].dropna() if any(c.startswith("mon_") for c in S.columns) else pd.DataFrame()
M = {}
if not mon.empty:
    M = {"runs": int(len(mon)), "controllers": sorted(mon.controller.unique().tolist()),
         **{k: int(mon[k].sum()) for k in mon.columns if k.startswith("mon_")}}
json.dump(M, open(os.path.join(OUT, "v1_monitor.json"), "w"), indent=1)

# ---------------- faithfulness of executed decisions (Proposition 3), recomputed from logs
def obs_queues(text):
    return {int(k): int(v) for k, v in re.findall(r"Phase (\d+) \[[^\]]*\]: queue (\d+) veh", text)}
F = {}
for c in ("agentic", "agentic_noverify", "agentic_hier", "agentic_notrigger", "agentic_notwin"):
    ex = bad = 0
    for p in glob.glob(os.path.join(OUT, "runs", f"*_{c}_s*_x*", "decisions.jsonl")):
        if c == "agentic" and ("_agentic_no" in p or "_agentic_hier" in p): continue
        for l in open(p):
            e = json.loads(l)
            if e["agent"] in ("coordinator", "twin") or not e.get("accepted") or "proposal" not in e: continue
            ex += 1; q = obs_queues(e["obs"])
            try: ev = json.loads(e["reply"]).get("evidence") or []
            except Exception: ev = None
            if ev is None: continue
            ok = True
            for it in ev[:4]:
                try: k, v = int(it.get("phase")), float(it.get("queue"))
                except Exception: ok = False; break
                if k not in q or abs(v - q[k]) > max(2.0, 0.25 * q[k]): ok = False; break
            bad += not ok
    F[c] = {"executed_proposals": ex, "unfaithful_executed": bad}
json.dump(F, open(os.path.join(OUT, "v1_faithfulness.json"), "w"), indent=1)

# ---------------- figure: ablation effect per seed
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=False)
for ax, (sc, x, sl) in zip(axs, (("peak", 0.9, "Average demand"), ("incident", 0.9, "Crash"))):
    full = sel(sc, x, "agentic")
    for i, (c, lab) in enumerate(AB[1:6]):
        d = sel(sc, x, c); cm = d.index.intersection(full.index)
        if not len(cm): continue
        diff = (d.loc[cm, "mean_delay_s"] - full.loc[cm, "mean_delay_s"]).values
        ax.scatter(diff, [i] * len(diff), s=12, color="#3b6fb6", alpha=0.75)
        ax.plot([diff.mean()] * 2, [i - 0.25, i + 0.25], color="#e07b39", lw=2.2)
    ax.axvline(0, color="#555", lw=0.8); ax.set_yticks(range(5)); ax.set_yticklabels([l for _, l in AB[1:6]] if ax is axs[0] else [""] * 5, fontsize=7)
    ax.set_title(sl, fontsize=8); ax.set_xlabel("Delay change vs. full society (s)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_ablation5.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_ablation5.png"), dpi=220, bbox_inches="tight")
print(A.round(2).to_string()); print(Hd.drop(columns=["modes"]).round(2).to_string()); print(M); print(F)
