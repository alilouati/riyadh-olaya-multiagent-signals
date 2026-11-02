"""Numbers and LaTeX tables for the main benchmark.  python 08_numbers_tables.py <outputs_v2_dir> <paper_dir>"""
import os, sys, json, itertools
import numpy as np, pandas as pd
from scipy import stats as st
OUT, P = sys.argv[1:3]; os.makedirs(P, exist_ok=True)
S = pd.read_csv(os.path.join(OUT, "summary_clean.csv"))
B = S[(S.fault == 0) & (S.model.astype(str).str.startswith("llama3.2"))]
A = json.load(open(os.path.join(OUT, "audit_v2.json"))); FA = json.load(open(os.path.join(OUT, "fault_audit.json")))
M = {}
def mac(k, v): M[k] = v
def g(sc, x, c, d=B): return d[(d.scenario == sc) & (abs(d.scale - x) < 1e-6) & (d.controller == c)].set_index("seed").sort_index()
def perm(d):
    d = np.asarray(d, float); n = len(d); o = abs(d.mean())
    return sum(abs((d * np.array(s)).mean()) >= o - 1e-12 for s in itertools.product([1, -1], repeat=n)) / 2 ** n
SC = [("peak", 0.9, "Avg", "Average"), ("peak", 1.8, "Rush", "Rush"), ("incident", 0.9, "Crash", "Crash"), ("metro", 0.9, "Metro", "Metro surge"), ("emergency", 0.9, "Amb", "Ambulances")]
CT = [("fixed", "Fix", "Fixed-time"), ("actuated", "Act", "Actuated"), ("delaybased", "Del", "Delay-based"), ("maxpressure", "MP", "Max-pressure"),
      ("marl120", "MaA", "MARL (PPO, 120 s)"), ("marl30", "MaB", "MARL (PPO, 30 s)"), ("rule_twin", "Rule", "Rule agents + envelope"),
      ("llm_naive", "Naive", "LLM agents, no envelope"), ("agentic", "Ag", "LLM agents + envelope")]
# ---- main table: mean delay (served) / total delay incl. unserved / unserved, per scenario
with open(os.path.join(P, "tab_main.tex"), "w") as f:
    f.write("\\begin{table*}[t]\n\\centering\n\\caption{Traffic outcomes by scenario: mean delay of served vehicles (s), total delay per vehicle including insertion delay and vehicles not served by the end of the run (s), and vehicles not served. Means over seeds; $n$ = seeds (ten for the main comparison at average demand and in the crash).}\n\\label{tab:main}\n\\footnotesize\n\\setlength{\\tabcolsep}{2.6pt}\n\\begin{tabular}{@{}l" + "rrrr" * 5 + "@{}}\n\\toprule\n")
    f.write("& " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{s[3]}}}" for s in SC) + "\\\\\n")
    f.write("".join(f"\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(5)) + "\n")
    f.write("Controller & " + " & ".join(["$n$ & Mean & Total & Uns."] * 5) + "\\\\\n\\midrule\n")
    for c, ck, cl in CT:
        cells = []
        for sc, x, sk, sl in SC:
            d = g(sc, x, c)
            if d.empty: cells += ["--"] * 4; continue
            cells += [str(len(d)), f"{d.mean_delay_s.mean():.1f}", f"{d.total_delay_s.mean():.1f}", f"{d.unfinished.mean():.0f}"]
            mac(f"n{ck}{sk}Delay", f"{d.mean_delay_s.mean():.1f}"); mac(f"n{ck}{sk}Total", f"{d.total_delay_s.mean():.1f}"); mac(f"n{ck}{sk}Uns", f"{d.unfinished.mean():.0f}")
        f.write(cl + " & " + " & ".join(cells) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
# ---- paired 10-seed table
rows = []
for sc, x, sk, sl in SC[:1] + SC[2:3]:
    a = g(sc, x, "actuated")
    for c, ck, cl in [CT[4], CT[5], CT[6], CT[8]]:
        b = g(sc, x, c); cm = b.index.intersection(a.index)
        for m, mk in (("mean_delay_s", "M"), ("total_delay_s", "T")):
            d = (b.loc[cm, m] - a.loc[cm, m]).values; base = a.loc[cm, m].mean()
            pct = 100 * d.mean() / base; med = 100 * np.median(d / a.loc[cm, m].values)
            r = dict(sc=sl, c=cl, m=mk, n=len(cm), pct=pct, med=med, wins=int((d < 0).sum()), p=perm(d), pt=st.ttest_rel(b.loc[cm, m], a.loc[cm, m]).pvalue)
            rows.append(r)
            mac(f"p{ck}{sk}{mk}", f"{pct:+.1f}"); mac(f"md{ck}{sk}{mk}", f"{med:+.1f}"); mac(f"w{ck}{sk}{mk}", f"{r['wins']}/{len(cm)}"); mac(f"pv{ck}{sk}{mk}", f"{r['p']:.2f}")
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "paired10.csv"), index=False)
with open(os.path.join(P, "tab_paired.tex"), "w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Paired comparison with vehicle-actuated control on identical demand (ten seeds; nine for the rule agents). $\\bar\\Delta$: change of the mean; $\\W: seeds with lower delay than actuated control; $p$: exact two-sided sign-flip permutation test.}\n\\label{tab:paired}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\n& & \\multicolumn{3}{c}{Mean delay} & \\multicolumn{3}{c}{Total delay}\\\\\n\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\nScenario & Controller & $\\bar\\Delta$\\,\\% & W & $p$ & $\\bar\\Delta$\\,\\% & W & $p$\\\\\n\\midrule\n")
    for sl in T.sc.unique():
        first = True
        for cl in T.c.unique():
            m_ = T[(T.sc == sl) & (T.c == cl) & (T.m == "M")].iloc[0]; t_ = T[(T.sc == sl) & (T.c == cl) & (T.m == "T")].iloc[0]
            f.write(f"{sl if first else ''} & {cl} & {m_.pct:+.1f} & {m_.wins}/{m_.n} & {m_.p:.2f} & {t_.pct:+.1f} & {t_.wins}/{t_.n} & {t_.p:.2f}\\\\\n"); first = False
        f.write("\\midrule\n" if sl != T.sc.unique()[-1] else "")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
# ---- tail events: runs with more than 100 unserved vehicles among the ten-seed cells
for c, ck, cl in CT[1:2] + CT[4:7] + CT[8:9]:
    n = 0; k = 0
    for sc, x in (("peak", 0.9), ("incident", 0.9)):
        d = g(sc, x, c); n += len(d); k += int((d.unfinished > 100).sum())
    mac(f"tail{ck}", f"{k}"); mac(f"tailN{ck}", f"{n}")
# agentic without seed 10
for sc, x, sk in (("peak", 0.9, "Avg"), ("incident", 0.9, "Crash")):
    a = g(sc, x, "actuated"); b = g(sc, x, "agentic"); cm = [s for s in b.index.intersection(a.index) if s != 10]
    d = (b.loc[cm, "mean_delay_s"] - a.loc[cm, "mean_delay_s"]).values
    mac(f"pAgNoTen{sk}", f"{100 * d.mean() / a.loc[cm, 'mean_delay_s'].mean():+.1f}"); mac(f"wAgNoTen{sk}", f"{int((d < 0).sum())}/{len(cm)}"); mac(f"pvAgNoTen{sk}", f"{perm(d):.2f}")
    mac(f"uAgTen{sk}", f"{int(b.loc[10, 'unfinished'])}")
# ambulances
for c, ck, cl in CT:
    d = g("emergency", 0.9, c)
    if not d.empty: mac(f"amb{ck}", f"{d.ambulance_travel_s.mean():.0f}")
# rush wins/means
# ---- schema effect and audit
def acc(k, a="junction"): v = A.get(k, {}); return 100 * v.get(a + "_ok", 0) / max(1, v.get(a, 0))
mac("accJAg", f"{acc('agentic'):.0f}"); mac("accJNo", f"{acc('agentic_noschema'):.0f}")
mac("accCAg", f"{acc('agentic', 'coord'):.0f}"); mac("accCNo", f"{acc('agentic_noschema', 'coord'):.0f}")
mac("phaseErrNo", f"{A['agentic_noschema'].get('why_evidence_phase', 0)}"); mac("phaseErrAg", f"{A['agentic'].get('why_evidence_phase', 0)}")
mac("propAg", f"{A['agentic']['junction']:,}"); mac("propNo", f"{A['agentic_noschema']['junction']:,}")
mac("twinRejAg", f"{100 * (1 - A['agentic']['twin_ok'] / A['agentic']['twin']):.0f}")
ts = A.get("agentic_twinsel", {}); n_ = sum(ts.get(k, 0) for k in ("choice_keep", "choice_llm", "choice_rule"))
for k in ("keep", "llm", "rule"): mac(f"sel{k.capitalize()}", f"{100 * ts.get('choice_' + k, 0) / max(1, n_):.0f}")
# ---- faults
for k, v in FA.items():
    kind, ctrl = k.split("|"); kk = {"llm_naive": "Naive", "agentic": "Ag", "agentic_notwin": "NoTwin", "agentic_noverify": "NoVer"}[ctrl] + kind.capitalize()
    n = max(1, v.get("injected", 0)); mac(f"fInj{kk}", f"{v.get('injected', 0)}"); mac(f"fExec{kk}", f"{100 * v.get('executed', 0) / n:.0f}")
    mac(f"fRej{kk}", f"{100 * v.get('rejected_verifier', 0) / n:.0f}"); pv = max(1, v.get("passed_verifier", 0))
    mac(f"fTwinOfPassed{kk}", f"{100 * (v.get('passed_verifier', 0) - v.get('executed', 0)) / pv:.0f}"); mac(f"fPassed{kk}", f"{v.get('passed_verifier', 0)}")
F = S[S.fault > 0]
def fv(sc, c, kind):
    d = F[(F.scenario == sc) & (F.controller == c) & (F.fault_kind == kind)]; return d.total_delay_s.mean(), len(d)
for sc, sk in (("peak", "Avg"), ("incident", "Crash")):
    for c, ck in (("agentic", "Ag"), ("agentic_notwin", "NoTwin"), ("llm_naive", "Naive"), ("agentic_noverify", "NoVer")):
        for kind in ("harmful", "halluc"):
            v, n = fv(sc, c, kind)
            if n: mac(f"fT{ck}{kind.capitalize()}{sk}", f"{v:.1f}")
    for c, ck in (("agentic", "Ag"), ("llm_naive", "Naive"), ("agentic_notwin", "NoTwin"), ("agentic_noverify", "NoVer"), ("actuated", "Act")):
        d = g(sc, 0.9, c); d = d[d.index <= 3]
        if not d.empty: mac(f"cleanT{ck}{sk}", f"{d.total_delay_s.mean():.1f}")
# ---- variants (3 seeds) table
V = [("agentic", "LLM agents + envelope (schema, verifier, twin)"), ("agentic_noschema", "\\quad without schema-constrained output"),
     ("agentic_noverify", "\\quad without verifier"), ("agentic_notwin", "\\quad without twin"), ("agentic_twinsel", "\\quad twin selects keep / LLM / rule (300 s)"),
     ("agentic_nocoord", "\\quad without coordinator"), ("agentic_nomemory", "\\quad without memory"), ("llm_naive", "LLM agents, no envelope"), ("actuated", "Actuated control")]
with open(os.path.join(P, "tab_variants.tex"), "w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Envelope variants on seeds 1--3 (identical demand across rows): total delay per vehicle (s) and LLM calls per run.}\n\\label{tab:variants}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n& \\multicolumn{2}{c}{Average} & \\multicolumn{2}{c}{Crash}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\nVariant & Total & Calls & Total & Calls\\\\\n\\midrule\n")
    for c, cl in V:
        cells = []
        for sc in ("peak", "incident"):
            d = g(sc, 0.9, c); d = d[d.index <= 3]
            cells += ["--", "--"] if d.empty else [f"{d.total_delay_s.mean():.1f}", f"{d.llm_calls.mean():.0f}"]
        f.write(cl + " & " + " & ".join(cells) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
# ---- qwen
q = S[(S.model.astype(str).str.startswith("qwen")) & (S.fault == 0)]
mac("qwenT", f"{q.total_delay_s.mean():.1f}"); mac("qwenN", f"{len(q)}"); mac("qwenLat", f"{q.llm_latency_mean_s.mean():.1f}"); mac("qwenWall", f"{q.wall_s.mean() / 60:.0f}")
l3 = g("incident", 0.9, "agentic"); l3 = l3[l3.index.isin(q.seed)]
mac("llamaTq", f"{l3.total_delay_s.mean():.1f}"); mac("llamaLat", f"{B[B.controller == 'agentic'].llm_latency_mean_s.mean():.1f}")
mac("qwenRej", f"{100 * q.verify_reject.sum() / max(1, (q.verify_reject + q.verify_pass).sum()):.0f}")
mac("llamaRej", f"{100 * l3.verify_reject.sum() / max(1, (l3.verify_reject + l3.verify_pass).sum()):.0f}")
# ---- cost
ag = B[B.controller == "agentic"]; mac("wallAg", f"{ag.wall_s.mean() / 60:.0f}"); mac("callsAgLo", f"{ag.llm_calls.min():.0f}"); mac("callsAgHi", f"{ag.llm_calls.max():.0f}")
mac("latAg", f"{ag.llm_latency_mean_s.mean():.1f}"); mac("wallMarl", f"{B[B.controller.str.startswith('marl')].wall_s.mean():.0f}")
mac("wallAct", f"{B[B.controller == 'actuated'].wall_s.mean():.0f}"); mac("wallNaive", f"{B[B.controller == 'llm_naive'].wall_s.mean() / 60:.0f}")
for tag in ("marl120", "marl30"):
    m = json.load(open(os.path.join(OUT, f"{tag}_meta.json"))); k = "A" if tag == "marl120" else "B"
    mac(f"trainH{k}", f"{m['train_wall_s'] / 3600:.1f}"); mac(f"trainTr{k}", f"{m['transitions'] / 1e6:.2f}")
mac("nRuns", f"{len(S)}")
with open(os.path.join(P, "numbers.tex"), "w") as f:
    f.write("% generated by 08_numbers_tables.py\n")
    for k, v in M.items(): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(T.round(2).to_string()); print({k: v for k, v in M.items() if not k.startswith("n") or k.startswith("nRuns")})
