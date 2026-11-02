"""Paired comparisons against actuated control on common seeds -> macros + table."""
import os, sys, json, glob, itertools, math
import numpy as np, pandas as pd
from scipy import stats as st
OUT = sys.argv[1]
R = [json.load(open(f)) | {"rid": os.path.basename(os.path.dirname(f))} for f in glob.glob(os.path.join(OUT, "runs", "*", "summary.json"))]
S = pd.DataFrame(R); S = S[~S.rid.str.endswith("_gui")]
SCN = [("peak", 0.9, "Avg", "Average"), ("peak", 1.8, "Rush", "Rush"), ("incident", 0.9, "Crash", "Crash"), ("metro", 0.9, "Metro", "Metro surge"), ("emergency", 0.9, "Amb", "Ambulances")]
ORG = [("rule_twin", "Rule", "Rule society"), ("llm_naive", "Naive", "LLM, no institution"), ("agentic", "Ag", "LLM society, centralised"), ("agentic_hier", "Hier", "LLM society, hierarchical")]
def signflip(d):
    d = np.asarray(d, float); o = abs(d.mean())
    return sum(abs((d * np.array(s)).mean()) >= o - 1e-12 for s in itertools.product([1, -1], repeat=len(d))) / 2 ** len(d)
def g(sc, x, c): return S[(S.scenario == sc) & (abs(S.scale - x) < 1e-6) & (S.controller == c)].set_index("seed")
mac = []; rows = []
for sc, x, k, lab in SCN:
    a = g(sc, x, "actuated")
    for c, ck, cl in ORG:
        b = g(sc, x, c)
        if b.empty: continue
        cm = sorted(b.index.intersection(a.index))
        d = (b.loc[cm, "mean_delay_s"] - a.loc[cm, "mean_delay_s"]).values
        pct = 100 * d.mean() / a.loc[cm, "mean_delay_s"].mean()
        wins = int((d < 0).sum()); p = signflip(d)
        rows.append((lab, cl, len(cm), b.loc[cm, "mean_delay_s"].mean(), a.loc[cm, "mean_delay_s"].mean(), pct, wins, p,
                     b.loc[cm, "unfinished"].mean(), a.loc[cm, "unfinished"].mean()))
        mac += [(f"nP{ck}{k}", f"{pct:+.1f}"), (f"nW{ck}{k}", f"{wins}/{len(cm)}"), (f"nPv{ck}{k}", f"{p:.2f}")]
    if sc == "emergency":
        for c, ck, _ in ORG:
            b = g(sc, x, c)
            if b.empty: continue
            cm = sorted(b.index.intersection(a.index))
            mac += [(f"nAmbT{ck}", f"{b.loc[cm, 'ambulance_travel_s'].mean():.0f}"), (f"nAmbTActPair{ck}", f"{a.loc[cm, 'ambulance_travel_s'].mean():.0f}"),
                    (f"nAmbTPct{ck}", f"{100 * (b.loc[cm, 'ambulance_travel_s'].mean() / a.loc[cm, 'ambulance_travel_s'].mean() - 1):+.1f}")]
T = pd.DataFrame(rows, columns=["scenario", "org", "n", "delay", "act", "pct", "wins", "p", "uns", "uns_act"]); T.to_csv(os.path.join(OUT, "v1_paired.csv"), index=False)
with open(os.path.join(OUT, "tab_paired.tex"), "w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Paired comparison with vehicle-actuated control on common seeds ($n$). $\\Delta$: change in mean delay; wins: seeds in which the organisation had lower delay; $p$: exact two-sided sign-flip permutation test (with five seeds the smallest attainable value is 0.06).}\n\\label{tab:paired}\n\\small\n\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\nScenario & Organisation & $n$ & Delay (s) & Actuated (s) & $\\Delta$ (\\%) & Wins & $p$\\\\\n\\midrule\n")
    for sl in T.scenario.unique():
        d = T[T.scenario == sl]
        for i, (_, r) in enumerate(d.iterrows()):
            f.write(f"{sl if i == 0 else ''} & {r.org} & {r.n} & {r.delay:.1f} & {r.act:.1f} & {r.pct:+.1f} & {r.wins}/{r.n} & {r.p:.2f}\\\\\n")
        f.write("\\midrule\n" if sl != T.scenario.unique()[-1] else "")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
with open(os.path.join(OUT, "numbers_v1.tex"), "w") as f:
    for k, v in mac: f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(T.round(2).to_string())
