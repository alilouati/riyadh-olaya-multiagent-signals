"""Tables and figures for the paper from outputs/summary.csv and outputs/runs/*/{timeseries.csv,decisions.jsonl}.
Run in any Python with pandas+matplotlib:  python 05_analyse.py <outputs_dir> <figures_dir>"""
import os, sys, json, glob, collections, re
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "outputs"
FIG = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})

CTRL = ["fixed", "actuated", "delaybased", "maxpressure", "rule_twin", "llm_naive", "agentic",
        "agentic_notwin", "agentic_noverify", "agentic_nocoord", "agentic_nomemory"]
LAB = {"fixed": "Fixed-time", "actuated": "Actuated", "delaybased": "Delay-based", "maxpressure": "Max-pressure",
       "rule_twin": "Rule + twin", "llm_naive": "LLM (unguarded)", "agentic": "Agentic (ours)", "agentic_notwin": "w/o twin",
       "agentic_noverify": "w/o verifier", "agentic_nocoord": "w/o coordinator", "agentic_nomemory": "w/o memory"}
COL = {"fixed": "#8c8c8c", "actuated": "#3b6fb6", "delaybased": "#6aa2d8", "maxpressure": "#b0b0d8",
       "rule_twin": "#2e9e6a", "llm_naive": "#c0392b", "agentic": "#e07b39", "agentic_notwin": "#f2b48c", "agentic_noverify": "#f5c9a7",
       "agentic_nocoord": "#d9a066", "agentic_nomemory": "#efd2b0"}
SCN = [("peak", 0.9, "Average demand"), ("peak", 1.8, "Evening rush"), ("incident", 0.9, "Crash on Olaya St"),
       ("metro", 0.9, "Metro crowd surge"), ("emergency", 0.9, "Ambulances")]

S = pd.read_csv(os.path.join(OUT, "summary.csv"))
S["rid"] = S.scenario + "_" + S.controller + "_s" + S.seed.astype(str) + "_x" + S.scale.map(lambda v: f"{v:g}")
S = S.drop_duplicates("rid", keep="last")          # latest run of each configuration
def _calls(r):
    p = os.path.join(OUT, "runs", r.rid, "decisions.jsonl")
    if r.controller in ("rule_twin",) or not os.path.exists(p): return 0
    return sum(1 for l in open(p) if '"agent": "twin"' not in l)
S["llm_calls"] = [c if (c and c > 0) else _calls(r) for c, r in zip(S.llm_calls.fillna(0), S.itertuples())]
S.to_csv(os.path.join(OUT, "summary_clean.csv"), index=False)

# ------------------------------------------------------------------ main table
metrics = [("mean_delay_s", "Delay (s)"), ("tti", "TTI"), ("unfinished", "Unserved"), ("mean_stops", "Stops"),
           ("ev_wh_per_km", "EV Wh/km"), ("ice_co2_g_per_km", "CO$_2$ g/km"), ("bus_delay_s", "Bus delay (s)"),
           ("ambulance_travel_s", "Amb. travel (s)")]
rows = []
for sc, x, sl in SCN:
    for c in CTRL:
        d = S[(S.scenario == sc) & (abs(S.scale - x) < 1e-6) & (S.controller == c)]
        if d.empty: continue
        r = {"scenario": sl, "controller": LAB[c], "n": len(d)}
        for m, _ in metrics:
            v = d[m].astype(float)
            r[m] = v.mean(); r[m + "_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
        for m in ("llm_calls", "llm_latency_mean_s", "verify_reject", "verify_pass", "twin_rejected", "twin_evals", "triggers"):
            r[m] = d[m].astype(float).mean() if m in d else np.nan
        rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(os.path.join(OUT, "results_table.csv"), index=False)

def fmt(v, sd, k):
    if pd.isna(v): return "--"
    if k in ("unfinished",): s = f"{v:.0f}"
    elif k in ("tti", "mean_stops"): s = f"{v:.2f}"
    else: s = f"{v:.0f}" if v >= 100 else f"{v:.1f}"
    return s
with open(os.path.join(OUT, "tab_results.tex"), "w") as f:
    cols = metrics[:7]
    f.write("\\begin{table*}[t]\n\\centering\n\\caption{Performance by scenario and controller (mean over seeds; vehicles departing after the 10-min warm-up). Delay is mean\\,$\\pm$\\,standard deviation over three seeds. Best value per scenario in bold.}\n\\label{tab:results}\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n")
    f.write("\\begin{tabular}{@{}ll" + "r" * len(cols) + "@{}}\n\\toprule\nScenario & Controller & " + " & ".join(c[1] for c in cols) + "\\\\\n\\midrule\n")
    for sl in T.scenario.unique():
        d = T[(T.scenario == sl) & (~T.controller.str.startswith("w/o"))]
        best = {m: (d[m].min() if m not in () else d[m].max()) for m, _ in cols}
        for i, (_, r) in enumerate(d.iterrows()):
            cells = []
            for m, _ in cols:
                s = fmt(r[m], r.get(m + "_sd"), m)
                if not pd.isna(r[m]) and abs(r[m] - best[m]) < 1e-9 and len(d) > 1: s = "\\textbf{" + s + "}"
                if m == "mean_delay_s" and not pd.isna(r.get(m + "_sd")): s += f"\\,$\\pm$\\,{r[m + '_sd']:.1f}"
                cells.append(s)
            f.write((sl if i == 0 else "") + " & " + r["controller"] + " & " + " & ".join(cells) + "\\\\\n")
        f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

# ------------------------------------------------------------------ figure: delay and unserved by scenario
main = ["fixed", "actuated", "delaybased", "maxpressure", "rule_twin", "llm_naive", "agentic"]
fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.3))
for ax, (m, lab) in zip(axs, [("mean_delay_s", "Mean delay (s)"), ("unfinished", "Unserved vehicles"), ("ev_wh_per_km", "EV energy (Wh/km)")]):
    w = 0.11; xs = np.arange(len(SCN))
    for i, c in enumerate(main):
        vals, err = [], []
        for sc, x, _ in SCN:
            d = S[(S.scenario == sc) & (abs(S.scale - x) < 1e-6) & (S.controller == c)][m].astype(float)
            vals.append(d.mean() if len(d) else np.nan); err.append(d.std(ddof=1) if len(d) > 1 else 0)
        ax.bar(xs + (i - len(main) / 2 + 0.5) * w, vals, w, yerr=err, color=COL[c], label=LAB[c], error_kw={"lw": 0.6})
    ax.set_xticks(xs); ax.set_xticklabels(["Avg.", "Rush", "Crash", "Metro", "Amb."], fontsize=7); ax.set_title(lab, fontsize=8)
    if m == "ev_wh_per_km": ax.set_ylim(220, 270)
axs[0].legend(ncol=7, fontsize=6.3, loc="upper left", bbox_to_anchor=(0, 1.28), frameon=False, columnspacing=0.8, handlelength=1.2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_main_results.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_main_results.png"), dpi=200, bbox_inches="tight")

# ------------------------------------------------------------------ figure: incident time series (seed 1)
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.2))
for ax, (sc, x, sl) in zip(axs, [("incident", 0.9, "Crash on Olaya St (15 min, 2 lanes)"), ("metro", 0.9, "Metro crowd surge (20 min)")]):
    for c in main:
        p = os.path.join(OUT, "runs", f"{sc}_{c}_s1_x{x:g}", "timeseries.csv")
        if not os.path.exists(p): continue
        t = pd.read_csv(p)
        ax.plot(t.time / 60, t.halting_agent_area, color=COL[c], lw=1.2 if c == "agentic" else 0.8, label=LAB[c])
    ax.axvspan(25, 40 if sc == "incident" else 45, color="#f4d03f", alpha=0.18, lw=0)
    ax.set_xlabel("Time (min)"); ax.set_ylabel("Halting vehicles (controlled lanes)"); ax.set_title(sl, fontsize=8)
axs[0].legend(fontsize=6, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_timeseries.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_timeseries.png"), dpi=200, bbox_inches="tight")

# ------------------------------------------------------------------ decision audit
audit = []
for d in sorted(glob.glob(os.path.join(OUT, "runs", "*_s*_x*"))):
    rid = os.path.basename(d)
    if not any(k in rid for k in ("agentic", "llm_naive")) or rid.endswith("_gui"): continue
    p = os.path.join(d, "decisions.jsonl")
    if not os.path.exists(p): continue
    why = collections.Counter(); n = acc = tw = twa = co = coa = 0; modes = collections.Counter()
    for line in open(p):
        try: r = json.loads(line)
        except Exception: continue
        if r.get("agent") == "twin":
            tw += 1; twa += bool(r.get("accepted"))
        elif r.get("agent") == "coordinator":
            co += 1; coa += bool(r.get("accepted"))
            try: modes[json.loads(r["reply"]).get("mode", "?")] += 1
            except Exception: modes["unparsed"] += 1
        else:
            n += 1; acc += bool(r.get("accepted"))
            for w in r.get("why", []): why[re.sub(r"_p\d+$", "", w)] += 1
    audit.append({"run": rid, "junction_decisions": n, "accepted": acc, "twin_checks": tw, "twin_accepted": twa,
                  "coord_calls": co, "coord_accepted": coa, "modes": dict(modes), "reject_reasons": dict(why)})
json.dump(audit, open(os.path.join(OUT, "decision_audit.json"), "w"), indent=1)
print(T[["scenario", "controller", "n", "mean_delay_s", "unfinished", "tti", "ev_wh_per_km", "bus_delay_s", "ambulance_travel_s", "llm_calls"]].round(2).to_string())
for a in audit: print(a)

# ------------------------------------------------------------------ ablation and agent-behaviour tables
def row(sc, x, c):
    d = S[(S.scenario == sc) & (abs(S.scale - x) < 1e-6) & (S.controller == c)]
    return d if not d.empty else None
with open(os.path.join(OUT, "tab_ablation.tex"), "w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Ablation on seed 1 (identical demand for every row). Delay in s; calls are LLM calls per run.}\n\\label{tab:ablation}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n")
    f.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n& \\multicolumn{3}{c}{Average demand} & \\multicolumn{3}{c}{Crash on Olaya St}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\nVariant & Delay & Unserved & Calls & Delay & Unserved & Calls\\\\\n\\midrule\n")
    for c in ["agentic", "agentic_notwin", "agentic_noverify", "agentic_nocoord", "agentic_nomemory", "rule_twin", "llm_naive", "actuated"]:
        cells = []
        for sc in ("peak", "incident"):
            d = row(sc, 0.9, c)
            if d is not None: d = d[d.seed == 1]
            if d is not None and d.empty: d = None
            if d is None: cells += ["--"] * 3; continue
            cells += [f"{d.mean_delay_s.mean():.1f}", f"{d.unfinished.mean():.0f}", f"{d.llm_calls.mean():.0f}" if c not in ("actuated", "rule_twin") else "0"]
        f.write(LAB[c] + " & " + " & ".join(cells) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
ag = [a for a in audit if "_agentic_" in a["run"] and a["run"].split("_agentic_")[1].startswith("s")]
tot = collections.Counter(); J = A_ = TW = TWA = CO = COA = 0
for a in ag:
    J += a["junction_decisions"]; A_ += a["accepted"]; TW += a["twin_checks"]; TWA += a["twin_accepted"]; CO += a["coord_calls"]; COA += a["coord_accepted"]
    tot.update(a["reject_reasons"])
modes = collections.Counter()
for a in ag: modes.update(a["modes"])
json.dump({"runs": len(ag), "junction_decisions": J, "accepted": A_, "twin_checks": TW, "twin_accepted": TWA, "coord_calls": CO,
           "coord_accepted": COA, "reject_reasons": dict(tot), "modes": dict(modes)}, open(os.path.join(OUT, "agent_totals.json"), "w"), indent=1)
print("agent totals", J, A_, TW, TWA, CO, COA, dict(tot), dict(modes))

# ------------------------------------------------------------------ LaTeX macros with every number quoted in the text
SK = {"Average demand": "Avg", "Evening rush": "Rush", "Crash on Olaya St": "Crash", "Metro crowd surge": "Metro", "Ambulances": "Amb"}
CK = {"Fixed-time": "Fix", "Actuated": "Act", "Delay-based": "Del", "Max-pressure": "MP", "Rule + twin": "Rule", "LLM (unguarded)": "Naive",
      "Agentic (ours)": "Ag", "w/o twin": "NoTwin", "w/o verifier": "NoVer", "w/o coordinator": "NoCoord", "w/o memory": "NoMem"}
MK = {"mean_delay_s": ("Delay", "{:.1f}"), "unfinished": ("Unserved", "{:.0f}"), "tti": ("TTI", "{:.2f}"), "ev_wh_per_km": ("EV", "{:.1f}"),
      "bus_delay_s": ("Bus", "{:.0f}"), "ambulance_travel_s": ("AmbT", "{:.0f}"), "llm_calls": ("Calls", "{:.0f}"), "mean_stops": ("Stops", "{:.2f}")}
with open(os.path.join(OUT, "numbers.tex"), "w") as f:
    f.write("% generated by 05_analyse.py - do not edit\n")
    for _, r in T.iterrows():
        s_, c_ = SK.get(r.scenario), CK.get(r.controller)
        if not s_ or not c_: continue
        f.write(f"\\newcommand{{\\n{c_}{s_}N}}{{{int(r.n)}}}\n")
        for m, (mk, fm) in MK.items():
            if m in r and not pd.isna(r[m]): f.write(f"\\newcommand{{\\n{c_}{s_}{mk}}}{{{fm.format(r[m])}}}\n")
    for s_ in SK:
        for ref in ("Actuated", "Rule + twin", "Fixed-time"):
            a = T[(T.scenario == s_) & (T.controller == "Agentic (ours)")]; b = T[(T.scenario == s_) & (T.controller == ref)]
            if len(a) and len(b):
                for m, mk in (("mean_delay_s", "Delay"), ("unfinished", "Unserved"), ("bus_delay_s", "Bus")):
                    bv = float(b[m].iloc[0]); av = float(a[m].iloc[0])
                    if bv and not pd.isna(bv) and not pd.isna(av):
                        f.write(f"\\newcommand{{\\nPct{SK[s_]}{mk}vs{CK[ref]}}}{{{100 * (av - bv) / bv:+.1f}}}\n")
    tt = json.load(open(os.path.join(OUT, "agent_totals.json")))
    for k, v in [("Runs", tt["runs"]), ("JDec", tt["junction_decisions"]), ("JAcc", tt["accepted"]), ("TwinChk", tt["twin_checks"]),
                 ("TwinAcc", tt["twin_accepted"]), ("CoordCalls", tt["coord_calls"]), ("CoordAcc", tt["coord_accepted"])]:
        f.write(f"\\newcommand{{\\nTot{k}}}{{{v:,}}}\n")
    J_ = max(1, tt["junction_decisions"])
    f.write(f"\\newcommand{{\\nTotRejPct}}{{{100 * (1 - tt['accepted'] / J_):.0f}}}\n")
    for k, v in tt["reject_reasons"].items():
        f.write(f"\\newcommand{{\\nRej{''.join(w.capitalize() for w in k.split('_'))}}}{{{v}}}\n")
print("wrote numbers.tex")

# ------------------------------------------------------------------ run counts, wall time and LLM latency per controller
with open(os.path.join(OUT, "numbers.tex"), "a") as f:
    f.write(f"\\newcommand{{\\nRunsTotal}}{{{len(S)}}}\n")
    for c, lab in LAB.items():
        d = S[S.controller == c]
        if d.empty: continue
        k = CK.get(lab)
        if not k: continue
        f.write(f"\\newcommand{{\\nRuns{k}}}{{{len(d)}}}\n")
        f.write(f"\\newcommand{{\\nWall{k}}}{{{d.wall_s.mean() / 60:.1f}}}\n")
        if "llm_latency_mean_s" in d and d.llm_latency_mean_s.notna().any():
            f.write(f"\\newcommand{{\\nLat{k}}}{{{d.llm_latency_mean_s.dropna().mean():.2f}}}\n")
        if d.llm_calls.sum() > 0:
            f.write(f"\\newcommand{{\\nCallsMean{k}}}{{{d.llm_calls.mean():.0f}}}\n")
    veh = S[(S.controller == "fixed")]
    for x, k in ((0.9, "Avg"), (1.8, "Rush")):
        v = veh[(abs(veh.scale - x) < 1e-6) & (veh.scenario == "peak")].vehicles
        if len(v): f.write(f"\\newcommand{{\\nVeh{k}}}{{{int(v.mean()):,}}}\n")
print("appended run statistics")

# ------------------------------------------------------------------ figure: decision audit of the full agentic controller
REASON = {"evidence_phase": "Cites non-existent phase", "favours_empty_phase": "Favours empty phase", "evidence_mismatch": "Cites wrong queue",
          "evidence_format": "Malformed evidence", "weights_len": "Wrong no. of weights", "no_evidence": "No evidence", "priority_unjustified": "Unjustified priority"}
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.1), gridspec_kw={"width_ratios": [1.1, 1]})
rr = sorted(tt["reject_reasons"].items(), key=lambda kv: kv[1])
axs[0].barh([REASON.get(k, k) for k, _ in rr], [v for _, v in rr], color="#3b6fb6")
for i, (_, v) in enumerate(rr): axs[0].text(v + 15, i, f"{v}", va="center", fontsize=6.5)
axs[0].set_xlabel("Rejected junction proposals (15 runs)"); axs[0].set_title("Verifier rejection causes", fontsize=8)
scn = [("peak_agentic_s", "x0.9", "Average"), ("peak_agentic_s", "x1.8", "Rush"), ("incident_agentic_s", "", "Crash"), ("metro_agentic_s", "", "Metro"), ("emergency_agentic_s", "", "Ambul.")]
acc, twa, coa = [], [], []
for pre, x, _ in scn:
    A = [a for a in ag if a["run"].startswith(pre) and a["run"].endswith(x if x else "x0.9")]
    acc.append(100 * sum(a["accepted"] for a in A) / max(1, sum(a["junction_decisions"] for a in A)))
    twa.append(100 * sum(a["twin_accepted"] for a in A) / max(1, sum(a["twin_checks"] for a in A)))
    coa.append(100 * sum(a["coord_accepted"] for a in A) / max(1, sum(a["coord_calls"] for a in A)))
xs = np.arange(len(scn)); w = 0.27
axs[1].bar(xs - w, acc, w, color="#e07b39", label="Junction proposals passing verifier")
axs[1].bar(xs, twa, w, color="#3b6fb6", label="Plan sets accepted by twin")
axs[1].bar(xs + w, coa, w, color="#8e44ad", label="Coordinator replies accepted")
axs[1].set_xticks(xs); axs[1].set_xticklabels([s[2] for s in scn], fontsize=7); axs[1].set_ylim(0, 100); axs[1].set_ylabel("%")
axs[1].set_title("Acceptance by scenario", fontsize=8); axs[1].legend(fontsize=5.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_audit.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_audit.png"), dpi=200, bbox_inches="tight")
with open(os.path.join(OUT, "numbers.tex"), "a") as f:
    f.write(f"\\newcommand{{\\nTwinRejPct}}{{{100 * (1 - tt['twin_accepted'] / max(1, tt['twin_checks'])):.0f}}}\n")
    f.write(f"\\newcommand{{\\nCoordUnparsed}}{{{tt['modes'].get('unparsed', 0)}}}\n")
    f.write(f"\\newcommand{{\\nCoordUnparsedPct}}{{{100 * tt['modes'].get('unparsed', 0) / max(1, tt['coord_calls']):.0f}}}\n")
    f.write(f"\\newcommand{{\\nCoordEmergency}}{{{tt['modes'].get('emergency', 0)}}}\n")
    for nm, v in zip(["Avg", "Rush", "Crash", "Metro", "Amb"], acc): f.write(f"\\newcommand{{\\nAccPct{nm}}}{{{v:.0f}}}\n")
print("audit figure")

# ------------------------------------------------------------------ a few derived comparisons used in the text
def tv(sc, c, m):
    d = T[(T.scenario == sc) & (T.controller == c)]
    return float(d[m].iloc[0]) if len(d) and not pd.isna(d[m].iloc[0]) else None
with open(os.path.join(OUT, "numbers.tex"), "a") as f:
    for ref, k in (("Actuated", "Act"), ("Rule + twin", "Rule"), ("Fixed-time", "Fix")):
        a, b = tv("Ambulances", "Agentic (ours)", "ambulance_travel_s"), tv("Ambulances", ref, "ambulance_travel_s")
        if a and b: f.write(f"\\newcommand{{\\nPctAmbAmbTvs{k}}}{{{100 * (a - b) / b:+.1f}}}\n")
    for sc, k in (("Average demand", "Avg"), ("Evening rush", "Rush"), ("Crash on Olaya St", "Crash")):
        a, b = tv(sc, "Agentic (ours)", "llm_calls"), tv(sc, "LLM (unguarded)", "llm_calls")
        if a and b: f.write(f"\\newcommand{{\\nCallSave{k}}}{{{100 * (1 - a / b):.0f}}}\n")
        a, b = tv(sc, "LLM (unguarded)", "mean_delay_s"), tv(sc, "Actuated", "mean_delay_s")
        if a and b: f.write(f"\\newcommand{{\\nPct{k}DelayNaivevsAct}}{{{100 * (a - b) / b:+.1f}}}\n")
        a, b = tv(sc, "Rule + twin", "mean_delay_s"), tv(sc, "Actuated", "mean_delay_s")
        if a and b: f.write(f"\\newcommand{{\\nPct{k}DelayRulevsAct}}{{{100 * (a - b) / b:+.1f}}}\n")
    for sc, k in (("Metro crowd surge", "Metro"), ("Ambulances", "Amb")):
        a, b = tv(sc, "Rule + twin", "mean_delay_s"), tv(sc, "Actuated", "mean_delay_s")
        if a and b: f.write(f"\\newcommand{{\\nPct{k}DelayRulevsAct}}{{{100 * (a - b) / b:+.1f}}}\n")
print("derived")
