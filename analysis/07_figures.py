"""Figures for the main benchmark (version-2 experiments).
python 07_figures.py <outputs_v2_dir> <fig_dir> <net.xml> <tls_map.json>"""
import os, sys, json, glob, re, collections, xml.etree.ElementTree as ET
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.lines import Line2D
OUT, FIG, NET, TMAP = sys.argv[1:5]; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
S = pd.read_csv(os.path.join(OUT, "summary_clean.csv"))
B = S[(S.fault == 0) & (S.model.astype(str).str.startswith("llama3.2"))]
COL = {"actuated": "#3b6fb6", "marl120": "#6a3d9a", "marl30": "#b28dd6", "rule_twin": "#2e9e6a", "llm_naive": "#c0392b", "agentic": "#e07b39", "fixed": "#8c8c8c"}
LAB = {"actuated": "Actuated", "marl120": "MARL, 120 s", "marl30": "MARL, 30 s", "rule_twin": "Rule agents + envelope", "llm_naive": "LLM, no envelope",
       "agentic": "LLM agents + envelope", "fixed": "Fixed-time"}

# ---------------- Fig. 1: safety envelope pipeline
fig, ax = plt.subplots(figsize=(7.16, 2.3)); ax.set_xlim(0, 100); ax.set_ylim(-1.5, 30); ax.axis("off")
def box(x, y, w, h, t, s, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc=fc, ec="#333", lw=0.7))
    ax.text(x + w / 2, y + h - 1.6, t, ha="center", va="top", fontsize=6.4, fontweight="bold")
    ax.text(x + w / 2, y + h - 4.6, s, ha="center", va="top", fontsize=5.5, linespacing=1.22)
def arr(a, b, t=""):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#444"))
    if t: ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.9, t, ha="center", fontsize=5.6, color="#444")
box(0.5, 9, 13.5, 17, "SUMO network", "31 signals\nqueues, spillback\nevent messages\n(crash, metro, ambulance)", "#eaf6ee")
box(17, 9, 14, 17, "LLM agents", "31 junction agents\n+ coordinator\nLlama 3.2 3B (local)\nreply = JSON plan", "#f3eefb")
box(34.5, 9, 13, 17, "(1) Schema", "decoding restricted\nto valid phases,\nweight bounds,\n<= 3 targets", "#fff6e6")
box(51, 9, 13, 17, "(2) Verifier", "evidence matches\nobservation;\nno empty-phase\nfavouring; priority\nonly when justified", "#fff6e6")
box(67.5, 9, 13, 17, "(3) Twin", "copy of live state;\n120-s or 300-s look-\nahead; execute or\nkeep (or select\nkeep / LLM / rule)", "#fff6e6")
box(83.5, 9, 16, 17, "(4) Actuated logic", "agents only rescale\nmax greens (x0.5-2)\nor request a short\npriority; min green,\norder, clearance fixed", "#eef3fb")
arr((14.2, 17.5), (17, 17.5))
arr((31, 17.5), (34.5, 17.5)); arr((47.5, 17.5), (51, 17.5)); arr((64, 17.5), (67.5, 17.5)); arr((80.5, 17.5), (83.5, 17.5))
ax.annotate("", xy=(7, 8.6), xytext=(91.5, 8.6), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#444", connectionstyle="arc3,rad=-0.12"))
ax.text(49, 0.3, "signal timings applied every 120 s; every message and verdict logged", ha="center", fontsize=6.2, color="#444")
ax.text(57.5, 28.6, "safety envelope (deterministic)", ha="center", fontsize=6.8, color="#7a5a00")
ax.plot([34, 99.3], [27.4, 27.4], color="#c9a227", lw=0.8)
fig.savefig(os.path.join(FIG, "fig_envelope.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_envelope.png"), dpi=220, bbox_inches="tight"); plt.close(fig)

# ---------------- Fig. 2: network map, junction classes from the logs
root = ET.parse(NET).getroot()
loc = root.find("location");
fig, ax = plt.subplots(figsize=(3.5, 3.4))
for e in root.findall("edge"):
    if e.get("function") == "internal": continue
    lanes = e.findall("lane")
    if not lanes or "passenger" in (lanes[0].get("disallow") or "") or (lanes[0].get("allow") or "").startswith("tram"): continue
    sh = np.array([[float(v) for v in p.split(",")] for p in lanes[len(lanes) // 2].get("shape").split()])
    ax.plot(sh[:, 0], sh[:, 1], color="#bdbdbd", lw=0.25 + 0.25 * len(lanes), solid_capstyle="round", zorder=1)
J = {j.get("id"): (float(j.get("x")), float(j.get("y"))) for j in root.findall("junction")}
nph = {}
f = os.path.join(OUT, "runs", "peak_agentic_s1_x0.9", "decisions.jsonl")
for l in open(f):
    try: d = json.loads(l)
    except Exception: continue
    if d["agent"] in ("coordinator", "twin"): continue
    nph[d["agent"]] = len(re.findall(r"Phase \d+ \[", d["obs"]))
tm = json.load(open(TMAP)); tls = {m["tls"]: m for m in tm if m["tls"]}
def tcoord(t):
    if t in J: return J[t]
    ids = [k for k in J if k in t]; return J[ids[0]] if ids else None
cm = {1: "#c0392b", 2: "#e07b39", 3: "#3b6fb6"}
for t, m in tls.items():
    c = tcoord(t)
    if c is None: continue
    k = nph.get(t)
    ax.scatter(*c, s=26 if "Olaya" in m["main"] else 16, color=cm.get(k, "#555"), edgecolor="k", lw=0.4, zorder=3,
               marker="s" if "Olaya" in m["main"] else "o")
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
for s_ in ax.spines.values(): s_.set_visible(False)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=cm[1], mec="k", label="1 controllable phase"),
                   Line2D([], [], marker="o", ls="", color=cm[2], mec="k", label="2 phases"),
                   Line2D([], [], marker="o", ls="", color=cm[3], mec="k", label="3 phases"),
                   Line2D([], [], marker="s", ls="", color="w", mec="k", label="on Olaya Street")], fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
xx = ax.get_xlim()[1] - 1200; yy = ax.get_ylim()[0] + 150
ax.plot([xx, xx + 1000], [yy, yy], color="k", lw=1); ax.text(xx + 500, yy + 80, "1 km", ha="center", fontsize=6)
fig.savefig(os.path.join(FIG, "fig_network_t.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_network_t.png"), dpi=220, bbox_inches="tight"); plt.close(fig)

# ---------------- Fig. 3: ten-seed paired comparison (total delay incl. unserved) at average demand and in the crash
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
ORD = ["marl120", "marl30", "rule_twin", "agentic"]
for ax, (sc, lab) in zip(axs, (("peak", "Average demand"), ("incident", "Crash on Olaya Street"))):
    a = B[(B.scenario == sc) & (abs(B.scale - 0.9) < 1e-6) & (B.controller == "actuated")].set_index("seed")
    for i, c in enumerate(ORD):
        b = B[(B.scenario == sc) & (abs(B.scale - 0.9) < 1e-6) & (B.controller == c)].set_index("seed")
        cmn = b.index.intersection(a.index)
        for k, (m, mk) in enumerate((("mean_delay_s", "o"), ("total_delay_s", "^"))):
            d = 100 * (b.loc[cmn, m] - a.loc[cmn, m]) / a.loc[cmn, m]
            x = i + (k - 0.5) * 0.32
            ax.scatter(np.full(len(d), x) + np.random.default_rng(i).uniform(-0.05, 0.05, len(d)), d.clip(upper=80), s=11, marker=mk,
                       color=COL[c], alpha=0.75, lw=0, zorder=3)
            ax.plot([x - 0.12, x + 0.12], [np.median(d)] * 2, color="k", lw=1.6, zorder=4)
    ax.axhline(0, color="#555", lw=0.7); ax.set_xticks(range(len(ORD))); ax.set_xticklabels([LAB[c].replace(" + ", "\n+ ") for c in ORD], fontsize=6.5)
    ax.set_title(lab, fontsize=8); ax.set_ylim(-35, 85)
axs[0].set_ylabel("Change vs. actuated control (%)")
axs[1].legend(handles=[Line2D([], [], marker="o", ls="", color="#555", label="mean delay (served vehicles)"),
                       Line2D([], [], marker="^", ls="", color="#555", label="total delay (incl. unserved)"),
                       Line2D([], [], color="k", lw=1.6, label="median over seeds")], fontsize=6, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_paired10.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_paired10.png"), dpi=220, bbox_inches="tight"); plt.close(fig)

# ---------------- Fig. 4: demand sweep (points per seed) and MARL learning curves
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.5), gridspec_kw={"width_ratios": [1.25, 1]})
sw = B[(B.scenario == "peak") & B.controller.isin(["fixed", "actuated", "rule_twin", "marl120", "marl30", "agentic"])]
for j, c in enumerate(["fixed", "actuated", "rule_twin", "marl120", "marl30", "agentic"]):
    d = sw[(sw.controller == c) & (sw.seed <= 3)].groupby("scale").total_delay_s
    xs = np.array(sorted(d.groups)); off = (j - 2.5) * 0.012
    med = [np.median(sw[(sw.controller == c) & (sw.seed <= 3) & (abs(sw.scale - x) < 1e-6)].total_delay_s) for x in xs]
    axs[0].plot(xs + off, med, color=COL[c], lw=1.1, label=LAB[c], marker="o", ms=2.5)
    for x in xs:
        v = sw[(sw.controller == c) & (sw.seed <= 3) & (abs(sw.scale - x) < 1e-6)].total_delay_s
        axs[0].vlines(x + off, v.min(), v.max(), color=COL[c], lw=0.8, alpha=0.6)
axs[0].set_xlabel("Demand scale (0.9 = average, 1.8 = evening rush)"); axs[0].set_ylabel("Total delay per vehicle (s)")
axs[0].set_yscale("log"); axs[0].legend(fontsize=5.8, frameon=False, ncol=2, loc="upper left"); axs[0].set_title("(a) Demand sweep: median and range, seeds 1-3", fontsize=7.5)
for tag, c in (("marl120", "marl120"), ("marl30", "marl30")):
    p = os.path.join(OUT, f"{tag}_train.csv")
    if not os.path.exists(p): continue
    T = pd.read_csv(p); T = T[T.scenario == "peak"]
    for sc_, ls in ((0.9, "-"), (1.8, "--")):
        t = T[abs(T.scale - sc_) < 1e-6]
        if len(t) < 5: continue
        axs[1].plot(t.episode, t.mean_halting.rolling(5, min_periods=1).mean(), color=COL[c], ls=ls, lw=1, label=f"{LAB[c]}, demand x{sc_:g}")
axs[1].set_xlabel("Training episode"); axs[1].set_ylabel("Mean halting vehicles (rolling mean of 5)"); axs[1].set_yscale("log")
axs[1].legend(fontsize=5.8, frameon=False); axs[1].set_title("(b) MARL training on held-out seeds 101-199", fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_sweep_marl.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_sweep_marl.png"), dpi=220, bbox_inches="tight"); plt.close(fig)

# ---------------- Fig. 5: fault containment
FA = json.load(open(os.path.join(OUT, "fault_audit.json")))
rows = [("halluc|llm_naive", "LLM, no envelope"), ("halluc|agentic_noverify", "envelope\nwithout verifier"), ("halluc|agentic", "full envelope"),
        ("harmful|llm_naive", "LLM, no envelope"), ("harmful|agentic_notwin", "envelope\nwithout twin"), ("harmful|agentic", "full envelope")]
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for i, (k, lab) in enumerate(rows):
    v = FA.get(k, {}); n = max(1, v.get("injected", 0))
    rv = 100 * v.get("rejected_verifier", 0) / n; ex = 100 * v.get("executed", 0) / n; tw = 100 - rv - ex
    y = i + (0.6 if i >= 3 else 0)
    ax.barh(y, rv, color="#2e9e6a", height=0.7); ax.barh(y, tw, left=rv, color="#c9a227", height=0.7); ax.barh(y, ex, left=rv + tw, color="#c0392b", height=0.7)
    ax.text(101, y, f"{ex:.0f} %", va="center", fontsize=6)
ax.set_yticks([i + (0.6 if i >= 3 else 0) for i in range(6)]); ax.set_yticklabels([r[1] for r in rows], fontsize=6.3); ax.invert_yaxis()
ax.set_xlim(0, 112); ax.set_xlabel("Share of injected faulty proposals (%)")
ax.text(-1, -0.95, "fabricated evidence", fontsize=6.5, fontweight="bold", ha="right"); ax.text(-1, 2.65, "plausible but harmful", fontsize=6.5, fontweight="bold", ha="right")
ax.legend(handles=[Patch(color="#2e9e6a", label="rejected by verifier"), Patch(color="#c9a227", label="blocked by twin"), Patch(color="#c0392b", label="executed")],
          fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.45, -0.42), ncol=3)
fig.savefig(os.path.join(FIG, "fig_faults.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, "fig_faults.png"), dpi=220, bbox_inches="tight"); plt.close(fig)
print("figs ok", len(nph), collections.Counter(nph.values()))
