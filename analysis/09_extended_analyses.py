"""Extended analyses of the benchmark: tail events, bootstrap CIs and power, secondary outcomes,
rejection reasons, look-ahead calibration, invocation and latency. Usage: python 09_extended_analyses.py <out_dir> <paper_dir> <fig_dir>"""
import sys, os, json, glob, collections, math, random
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

OUT, PAP, FIG = sys.argv[1:4]
R = os.path.join(OUT, "runs")
S = pd.read_csv(os.path.join(OUT, "summary_clean.csv"))
S["fault"] = S["fault"].fillna(0)
S = S[(S.fault == 0)]
if "model" in S: S = S[~S.model.fillna("").astype(str).str.contains("qwen")]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
MAC = []
def mac(k, v): MAC.append(f"\\newcommand{{\\{k}}}{{{v}}}")
CTRL = [("actuated", "Actuated"), ("marl120", "MARL-120"), ("marl30", "MARL-30"), ("rule_twin", "Rule agents + env."), ("agentic", "LLM agents + env.")]
SC = [("peak", "Average"), ("incident", "Crash")]

def decisions(path):
    for l in open(path):
        try: yield json.loads(l)
        except Exception: continue

# ---------- 1. bootstrap CIs and minimum detectable effect ----------
rng = np.random.default_rng(1)
rows = []
for sc, scn in SC:
    base = S[(S.scenario == sc) & (S.scale == 0.9) & (S.controller == "actuated")].set_index("seed")
    for c, cn in CTRL[1:]:
        x = S[(S.scenario == sc) & (S.scale == 0.9) & (S.controller == c)].set_index("seed")
        seeds = sorted(set(base.index) & set(x.index))
        for m, mn in [("mean_delay_s", "M"), ("total_delay_s", "T")]:
            b = base.loc[seeds, m].values; v = x.loc[seeds, m].values
            pct = 100 * (v.mean() - b.mean()) / b.mean()
            bs = []
            for _ in range(10000):
                i = rng.integers(0, len(seeds), len(seeds))
                bs.append(100 * (v[i].mean() - b[i].mean()) / b[i].mean())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            d = 100 * (v - b) / b; sd = d.std(ddof=1)
            mde = (2.262 if len(seeds) == 10 else 2.306) + 0.883
            mde = mde * sd / math.sqrt(len(seeds))
            rows.append((scn, cn, mn, len(seeds), pct, lo, hi, sd, mde))
B = pd.DataFrame(rows, columns=["scen", "ctrl", "m", "n", "pct", "lo", "hi", "sd", "mde"])
B.to_csv(os.path.join(OUT, "bootstrap_ci.csv"), index=False)
with open(os.path.join(PAP, "tab_ci.tex"), "w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Change relative to actuated control with 95\\,\\% paired bootstrap confidence intervals (10,000 resamples of seeds) and the minimum effect detectable with 80\\,\\% power at $\\alpha=0.05$ given the observed seed-to-seed spread (MDE, percentage points).}\n\\label{tab:ci}\n\\scriptsize\n\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular}{@{}llrrrr@{}}\n\\toprule\n& & \\multicolumn{2}{c}{Mean delay} & \\multicolumn{2}{c}{Total delay}\\\\\n\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\nScenario & Controller & $\\Delta$\\,\\% [95\\,\\% CI] & MDE & $\\Delta$\\,\\% [95\\,\\% CI] & MDE\\\\\n\\midrule\n")
    for scn in ["Average", "Crash"]:
        first = True
        for c, cn in CTRL[1:]:
            a = B[(B.scen == scn) & (B.ctrl == cn) & (B.m == "M")].iloc[0]; t = B[(B.scen == scn) & (B.ctrl == cn) & (B.m == "T")].iloc[0]
            f.write(f"{scn if first else ''} & {cn} & {a.pct:+.1f} [{a.lo:+.1f}, {a.hi:+.1f}] & {a.mde:.1f} & {t.pct:+.1f} [{t.lo:+.1f}, {t.hi:+.1f}] & {t.mde:.1f}\\\\\n")
            first = False
        if scn == "Average": f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
mm = B[B.m == "M"]
mac("mdeLo", f"{mm.mde.min():.0f}"); mac("mdeHi", f"{mm.mde.max():.0f}")
a = B[(B.scen == "Average") & (B.ctrl == "MARL-120") & (B.m == "M")].iloc[0]; mac("mdeMaAAvg", f"{a.mde:.0f}"); mac("ciMaAAvg", f"[{a.lo:+.1f}, {a.hi:+.1f}]")
a = B[(B.scen == "Average") & (B.ctrl == "LLM agents + env.") & (B.m == "M")].iloc[0]; mac("mdeAgAvg", f"{a.mde:.0f}"); mac("ciAgAvg", f"[{a.lo:+.1f}, {a.hi:+.1f}]")
a = B[(B.scen == "Crash") & (B.ctrl == "LLM agents + env.") & (B.m == "M")].iloc[0]; mac("mdeAgCrash", f"{a.mde:.0f}"); mac("ciAgCrash", f"[{a.lo:+.1f}, {a.hi:+.1f}]")

# ---------- 2. secondary outcomes ----------
SEC = [("mean_stops", "Stops/veh", "{:.2f}"), ("bus_delay_s", "Bus delay (s)", "{:.0f}"), ("ev_wh_per_km", "EV Wh/km", "{:.0f}"),
       ("ice_co2_g_per_km", "CO$_2$ g/km", "{:.0f}")]
with open(os.path.join(PAP, "tab_secondary.tex"), "w") as f:
    f.write("\\begin{table*}[t]\n\\centering\n\\caption{Secondary outcomes (means over seeds; ten seeds, nine for the rule agents): stops per vehicle, delay of line-9 buses on Olaya Street, energy intensity of battery electric vehicles, CO$_2$ intensity of combustion vehicles, junction-agent invocations and LLM calls per run.}\n\\label{tab:secondary}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}l" + "r" * 12 + "@{}}\n\\toprule\n")
    f.write("& \\multicolumn{6}{c}{Average demand} & \\multicolumn{6}{c}{Crash}\\\\\n\\cmidrule(lr){2-7}\\cmidrule(l){8-13}\n")
    hdr = " & ".join([h for _, h, _ in SEC] + ["Invoc.", "Calls"])
    f.write("Controller & " + hdr + " & " + hdr + "\\\\\n\\midrule\n")
    for c, cn in CTRL:
        cells = []
        for sc, _ in SC:
            x = S[(S.scenario == sc) & (S.scale == 0.9) & (S.controller == c)]
            cells += [fmt.format(x[k].mean()) for k, _, fmt in SEC]
            cells += [f"{x.triggers.mean():.0f}" if c in ("agentic", "rule_twin") else "--", f"{x.llm_calls.mean():.0f}" if c == "agentic" else "--"]
        f.write(cn + " & " + " & ".join(cells) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
for sc, k in SC:
    for c, cn in CTRL:
        x = S[(S.scenario == sc) & (S.scale == 0.9) & (S.controller == c)]
        tag = {"actuated": "Act", "marl120": "MaA", "marl30": "MaB", "rule_twin": "Rule", "agentic": "Ag"}[c] + ("Avg" if sc == "peak" else "Crash")
        mac("bus" + tag, f"{x.bus_delay_s.mean():.0f}"); mac("ev" + tag, f"{x.ev_wh_per_km.mean():.0f}"); mac("stops" + tag, f"{x.mean_stops.mean():.2f}")

# ---------- 3. tail events: time series ----------
def ts(sc, c, s):
    p = os.path.join(R, f"{sc}_{c}_s{s}_x0.9", "timeseries.csv")
    return pd.read_csv(p) if os.path.exists(p) else None
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.3))
for i, (sc, scn) in enumerate(SC):
    a = ax[i]
    for s in range(1, 10):
        t = ts(sc, "agentic", s)
        if t is not None: a.plot(t.time / 60, t.halting_agent_area, color="#9ecae1", lw=0.6, label="LLM agents, seeds 1--9" if s == 1 else None)
    for c, col, lab in [("actuated", "#333333", "Actuated, seed 10"), ("marl120", "#e6550d", "MARL-120, seed 10"), ("agentic", "#08519c", "LLM agents, seed 10")]:
        t = ts(sc, c, 10)
        if t is not None: a.plot(t.time / 60, t.halting_agent_area, color=col, lw=1.2, label=lab)
    if sc == "incident": a.axvspan(25, 40, color="#fdd0a2", alpha=0.5, lw=0, label="crash")
    a.axvline(60, color="grey", ls=":", lw=0.8)
    a.set_title(f"({'ab'[i]}) {scn}", fontsize=8); a.set_xlabel("Simulation time (min)"); a.set_ylabel("Halting vehicles")
ax[1].legend(fontsize=6.5, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_tail.pdf")); plt.close(fig)

# where did the gridlock form? spill-back flags and queues in junction observations, seed 10 vs seeds 1-9
def spill_by_junction(sc, s, t0=2400):
    cnt = collections.Counter(); q = collections.defaultdict(list)
    p = os.path.join(R, f"{sc}_agentic_s{s}_x0.9", "decisions.jsonl")
    if not os.path.exists(p): return cnt, q
    for d in decisions(p):
        if d.get("agent") in ("coordinator", "twin") or d.get("t", 0) < t0: continue
        obs = " ".join(d.get("obs") or []) if isinstance(d.get("obs"), list) else str(d.get("obs"))
        cnt[d.get("name")] += obs.count("spillback yes") + obs.count("spillback: yes")
    return cnt, q
tail = {}
for sc, scn in SC:
    c10, _ = spill_by_junction(sc, 10)
    tail[scn] = c10.most_common(3)
json.dump(tail, open(os.path.join(OUT, "tail_spill.json"), "w"), indent=1)
for sc, scn in SC:
    t10 = ts(sc, "agentic", 10); ta = ts(sc, "actuated", 10)
    k = "Avg" if sc == "peak" else "Crash"
    mac("tailPeak" + k, f"{t10.halting_agent_area.max():.0f}"); mac("tailPeakAct" + k, f"{ta.halting_agent_area.max():.0f}")
    # first time seed-10 halting exceeds 1.5x the actuated level, sustained
    r = t10.halting_agent_area.values / np.maximum(1, ta.halting_agent_area.values[:len(t10)])
    idx = next((i for i in range(len(r) - 3) if all(r[i:i + 3] > 1.5) and t10.halting_agent_area.values[i] > 50), None)
    mac("tailOnset" + k, f"{t10.time.values[idx] / 60:.0f}" if idx is not None else "--")

# ---------- 4. rejection reasons, schema fallback, look-ahead margins ----------
def norm(w):
    if w.startswith("evidence_mismatch"): return "evidence_mismatch"
    return w
cols = ["active", "lost", "none"]
why = {c: collections.Counter() for c in cols}; nprop = collections.Counter()
margins = []; calls_epoch = []; fbruns = []
for p in glob.glob(os.path.join(R, "*_agentic*_s*_x0.9", "decisions.jsonl")):
    run = os.path.dirname(p); name = os.path.basename(run)
    if not os.path.exists(os.path.join(run, "summary.json")): continue
    sm = json.load(open(os.path.join(run, "summary.json")))
    if sm.get("fault") or "qwen" in str(sm.get("model")): continue
    if not (name.startswith("peak_") or name.startswith("incident_")): continue
    ctrl = sm["controller"]
    if ctrl == "agentic_noschema": col = "none"
    elif ctrl == "agentic": col = "lost" if sm.get("schema_fallbacks") else "active"
    else: continue
    if col == "lost": fbruns.append(name)
    ep = collections.Counter()
    for d in decisions(p):
        ag = d.get("agent")
        if ag == "twin":
            if ctrl == "agentic" and d.get("score_keep", 0) > 0 and "score_new" in d:
                margins.append(100 * (d["score_new"] - d["score_keep"]) / d["score_keep"])
            continue
        if ag == "coordinator": continue
        nprop[col] += 1; ep[d.get("t")] += 1
        if not d.get("accepted"):
            w = d.get("why") or ["unknown"]
            why[col][norm(w[0] if isinstance(w, list) and w else str(w))] += 1
    if ctrl == "agentic": calls_epoch += list(ep.values())
for c in cols: mac("adm" + c.capitalize(), f"{100 * (1 - sum(why[c].values()) / max(1, nprop[c])):.0f}")
mac("fbRuns", str(len(fbruns))); mac("callsEpochMed", f"{np.median(calls_epoch):.0f}"); mac("callsEpochMax", f"{max(calls_epoch)}")
m = np.abs(np.array(margins)); mac("laN", f"{len(m):,}"); mac("laMed", f"{np.median(m):.1f}"); mac("laTwo", f"{100 * (m < 2).mean():.0f}"); mac("laFive", f"{100 * (m < 5).mean():.0f}")
json.dump({c: why[c].most_common() for c in cols} | {"n": dict(nprop), "fallback_runs": fbruns}, open(os.path.join(OUT, "reject_reasons.json"), "w"), indent=1)
LAB = {"priority_unjustified": "priority not justified (C4)", "favours_empty_phase": "favours an empty phase (C5)",
       "evidence_mismatch": "cited queue differs from detector (C3)", "no_evidence": "no evidence (C2)",
       "evidence_phase": "cites non-existent phase (C3)", "evidence_format": "malformed evidence (C1)", "weights_len": "wrong number of weights (C1)"}
with open(os.path.join(PAP, "tab_reasons.tex"), "w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Proposals rejected by the admissibility checker, by first failed condition, as a share of all junction proposals at average demand and in the crash: runs in which schema-constrained decoding stayed active, runs in which the client lost it after a server error, and the variant without schema (seeds 1--3).}\n\\label{tab:reasons}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lrrr@{}}\n\\toprule\nFirst failed condition & Schema & Schema lost & No schema\\\\\n\\midrule\n")
    keys = sorted(set().union(*[set(why[c]) for c in cols]), key=lambda k: -sum(why[c][k] / max(1, nprop[c]) for c in cols))
    for k in keys:
        f.write(LAB.get(k, k.replace("_", " ")) + " & " + " & ".join(f"{100 * why[c][k] / max(1, nprop[c]):.1f}" for c in cols) + "\\\\\n")
    f.write("\\midrule\nAdmissible (\\%) & " + " & ".join(f"{100 * (1 - sum(why[c].values()) / max(1, nprop[c])):.1f}" for c in cols) + "\\\\\n")
    f.write("Proposals & " + " & ".join(f"{nprop[c]:,}" for c in cols) + "\\\\\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# junction-level case study of the tail event and look-ahead margins
import re
def jseries(sc, s, jn="King Fahd Rd x Tahliah St"):
    out = []
    for d in decisions(os.path.join(R, f"{sc}_agentic_s{s}_x0.9", "decisions.jsonl")):
        if d.get("name") != jn: continue
        q = re.findall(r"queue (\d+) veh.*?longest wait (\d+) s.*?spillback (\w+)", d["obs"] if isinstance(d["obs"], str) else " ".join(d["obs"]))
        try: w = json.loads(d["reply"]).get("weights")
        except Exception: w = None
        out.append((d["t"], q, w if d.get("accepted") else None))
    return out
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.3))
js = jseries("peak", 10)
t = np.array([r[0] for r in js]) / 60
for k, col in [(0, "#08519c"), (1, "#74c476"), (2, "#e6550d")]:
    ax[0].plot(t, [int(r[1][k][1]) / 60 for r in js], marker="o", ms=2.5, lw=1, color=col, label=f"phase {k}")
    sp = [r[0] / 60 for r in js if r[1][k][2] == "yes"]
first = min(r[0] for r in js if any(x[2] == "yes" for x in r[1])) / 60
ax[0].axvspan(first, t.max() + 1, color="#fdd0a2", alpha=0.4, lw=0, label="downstream spill-back")
ax[0].set_xlabel("Simulation time (min)"); ax[0].set_ylabel("Longest wait on phase (min)")
ax[0].set_title("(a) King Fahd Rd x Tahliah St, average demand, seed 10", fontsize=8); ax[0].legend(fontsize=6, frameon=False, loc="upper left")
mac("tailSpillStart", f"{first:.0f}"); mac("tailMaxWait", f"{max(int(x[1]) for r in js for x in r[1]) / 60:.0f}")
mac("tailInvSeedTen", str(sum(1 for r in js if r[0] >= 2400)))
ax[1].hist(np.clip(margins, -20, 20), bins=40, color="#6baed6")
ax[1].axvline(2, color="#e6550d", ls="--", lw=1, label="acceptance tolerance (+2 %)")
ax[1].set_xlabel("Predicted change, candidate vs current plans (%)"); ax[1].set_ylabel("Look-ahead evaluations")
ax[1].set_title(f"(b) Look-ahead margins, LLM agents + envelope (n={len(margins):,})", fontsize=8); ax[1].legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_tailcase.pdf")); plt.close(fig)

# ---------- 5. compute ----------
A = S[(S.controller == "agentic") & (S.scale == 0.9) & S.scenario.isin(["peak", "incident"])]
mac("latLo", f"{A.llm_latency_mean_s.min():.1f}"); mac("latHi", f"{A.llm_latency_mean_s.max():.1f}")
mac("wallAgLo", f"{A.wall_s.min() / 60:.0f}"); mac("wallAgHi", f"{A.wall_s.max() / 60:.0f}")
with open(os.path.join(PAP, "tab_compute.tex"), "w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Computing cost per 75-min run at average demand (mean over seeds; one laptop, two runs in parallel). Training cost is incurred once per network.}\n\\label{tab:compute}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nController & Training & LLM calls & Latency (s) & Wall (min)\\\\\n\\midrule\n")
    for c, cn, tr in [("actuated", "Actuated", "--"), ("marl120", "MARL-120", "3.5\\,h"), ("marl30", "MARL-30", "3.8\\,h"), ("rule_twin", "Rule agents + env.", "--"),
                      ("llm_naive", "LLM agents, no env.", "--"), ("agentic", "LLM agents + env.", "--")]:
        x = S[(S.scenario == "peak") & (S.scale == 0.9) & (S.controller == c)]
        latc = f"{x.llm_latency_mean_s.mean():.1f}" if x.llm_calls.mean() > 0 else "--"
        f.write(f"{cn} & {tr} & {x.llm_calls.mean():.0f} & {latc} & {x.wall_s.mean() / 60:.1f}\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

open(os.path.join(PAP, "numbers2.tex"), "w").write("% generated by 09_extended_analyses.py\n" + "\n".join(MAC) + "\n")
print("\n".join(MAC)); print(json.dumps(tail)); print(json.dumps({c: why[c].most_common(8) for c in why}), dict(nprop))
