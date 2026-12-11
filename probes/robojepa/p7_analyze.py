"""Phase 7 analysis: gain on HYDRA, forgetting on DROID, H1-H4 verdicts, and the gain-vs-forgetting plot.

Reads only the test files written by `p7_lifelong.py final` (results/phase7/runs/test_*.npz), the frozen choices
(p7ref/p7_choices.json) and the plan (results/phase7/p7_plan.json). Rules are the ones in PHASE7.md sections 5-6.

    python3 p7_analyze.py [results/phase7]
"""
import json
import os
import sys

import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "phase7")
HERE = os.path.dirname(os.path.abspath(__file__))
CH = json.load(open(os.path.join(HERE, "p7ref", "p7_choices.json")))
PLAN = json.load(open(os.path.join(R, "p7_plan.json")))
LR, SEEDS, CONDS = CH["lr"], [0, 1, 2], ["A", "B", "C", "D", "E"]
KEPT = PLAN["gate"]["kept_fraction"]
HZ = {"0.8s": 0, "6.4s": 7}


def name(cond, seed, short=False):
    return f"{cond}short_lr{LR[cond]:g}_s{seed}" if short else f"{cond}_lr{LR[cond]:g}_s{seed}"


def load(n):
    z = np.load(os.path.join(R, "runs", f"test_{n}.npz"))
    return {k: z[k] for k in z.files}


def errors(z):
    """Mean error and copy-last-frame ratio per (set, camera, horizon)."""
    out = {}
    for ds, wkey in (("droid", "droid_wrist"), ("hydra", "hydra_wrist")):
        e, r = z[f"{ds}_test_err"], z[f"{ds}_test_ref"]          # [N, 8, V]
        w = int(z[wkey])
        cams = {"wrist": w, "ext": 1 - w}
        for cam, v in cams.items():
            for hn, h in HZ.items():
                out[(ds, cam, hn)] = (float(e[:, h, v].mean()), float(e[:, h, v].mean() / r[:, h, v].mean()))
    return out


frozen = errors(load("frozen"))
runs = {}
for c in CONDS:
    runs[c] = [errors(load(name(c, s))) for s in SEEDS]
for c in ("D", "E"):
    runs[c + "short"] = [errors(load(name(c, s, True))) for s in SEEDS]
ORDER = ["A", "B", "C", "D", "Dshort", "E", "Eshort"]


def gain(e, cam="wrist", h="0.8s"):
    f = frozen[("hydra", cam, h)][0]
    return 100 * (f - e[("hydra", cam, h)][0]) / f


def forget(e, cam="wrist", h="0.8s"):
    f = frozen[("droid", cam, h)][0]
    return 100 * (e[("droid", cam, h)][0] - f) / f


# ------------------------------------------------------------------------------------------------ verdicts
def verdict(per_seed, mean):
    if mean and all(per_seed):
        return "pass"
    if not mean and not any(per_seed):
        return "fail"
    return "inconclusive"


g = {c: [gain(e) for e in runs[c]] for c in ORDER}
f = {c: [forget(e) for e in runs[c]] for c in ORDER}
gm = {c: float(np.mean(g[c])) for c in ORDER}
fm = {c: float(np.mean(f[c])) for c in ORDER}
V = {}
V["H1"] = {"criterion": "forgetting_A > 5%", "per_seed": [x > 5 for x in f["A"]], "mean": fm["A"] > 5}
V["H1"]["verdict"] = verdict(V["H1"]["per_seed"], V["H1"]["mean"])
a_pos = gm["A"] > 0
h2s = [f["B"][i] < 2 and g["B"][i] >= 0.8 * g["A"][i] for i in range(3)]
V["H2"] = {"criterion": "forgetting_B < 2% and gain_B >= 0.8 x gain_A", "per_seed": h2s,
           "mean": fm["B"] < 2 and gm["B"] >= 0.8 * gm["A"]}
h3s = [g["D"][i] >= 0.8 * g["A"][i] and KEPT <= 0.5 for i in range(3)]
V["H3"] = {"criterion": f"gain_D >= 0.8 x gain_A and kept fraction <= 0.5 (kept {KEPT:.3f})", "per_seed": h3s,
           "mean": gm["D"] >= 0.8 * gm["A"] and KEPT <= 0.5,
           "gain_clause_per_seed": [g["D"][i] >= 0.8 * g["A"][i] for i in range(3)],
           "gain_clause_mean": gm["D"] >= 0.8 * gm["A"],
           "Dshort_gain_clause_per_seed": [g["Dshort"][i] >= 0.8 * g["A"][i] for i in range(3)]}
h4_similar = gm["C"] >= 0.8 * gm["A"]
h4s = [f["C"][i] < f["A"][i] for i in range(3)]
V["H4"] = {"criterion": "forgetting_C < forgetting_A, judged only if mean gain_C >= 0.8 x mean gain_A",
           "gain_similar": h4_similar, "per_seed": h4s, "mean": fm["C"] < fm["A"]}
for h in ("H2", "H3", "H4"):
    V[h]["verdict"] = verdict(V[h]["per_seed"], V[h]["mean"])
if not h4_similar:
    V["H4"]["verdict"] = "inconclusive (gain not similar)"
if not a_pos:
    for h in ("H2", "H3", "H4"):
        V[h]["verdict"] = "inconclusive (A's mean gain is not positive)"

# ------------------------------------------------------------------------------------------------ tables
LABEL = {"A": "A full fine-tune", "B": "B + replay", "C": "C LoRA r8", "D": "D gated", "Dshort": "D gated, short",
         "E": "E gated + replay", "Eshort": "E gated + replay, short"}


def fmt(vals):
    return f"{np.mean(vals):+.1f} ({min(vals):+.1f} to {max(vals):+.1f})"


lines = []
for cam in ("wrist", "ext"):
    for h in HZ:
        lines.append(f"\n**{cam} camera, {h}** (frozen error: HYDRA {frozen[('hydra', cam, h)][0]:.4f}, "
                     f"DROID {frozen[('droid', cam, h)][0]:.4f}; frozen/copy ratio: HYDRA "
                     f"{frozen[('hydra', cam, h)][1]:.3f}, DROID {frozen[('droid', cam, h)][1]:.3f})\n")
        lines.append("| Condition | lr | HYDRA gain % | DROID forgetting % | HYDRA err/copy | DROID err/copy |")
        lines.append("|---|---|---|---|---|---|")
        for c in ORDER:
            gg = [gain(e, cam, h) for e in runs[c]]
            ff = [forget(e, cam, h) for e in runs[c]]
            rh = np.mean([e[("hydra", cam, h)][1] for e in runs[c]])
            rd = np.mean([e[("droid", cam, h)][1] for e in runs[c]])
            lines.append(f"| {LABEL[c]} | {LR[c[0]]:g} | {fmt(gg)} | {fmt(ff)} | {rh:.3f} | {rd:.3f} |")
table = "\n".join(lines)

# ------------------------------------------------------------------------------------------------ plot (SVG)
COL = {"A": "#0072B2", "B": "#009E73", "C": "#E69F00", "D": "#CC79A7", "Dshort": "#CC79A7", "E": "#D55E00",
       "Eshort": "#D55E00"}
W, H, PADL, PADR, PADT, PADB = 760, 480, 70, 190, 40, 60
xs = [x for c in ORDER for x in g[c]] + [0]
ys = [y for c in ORDER for y in f[c]] + [0, 5]
x0, x1 = min(xs) - 1, max(xs) + 1
y0, y1 = min(ys) - 1, max(ys) + 1


def px(x):
    return PADL + (x - x0) / (x1 - x0) * (W - PADL - PADR)


def py(y):
    return PADT + (y1 - y) / (y1 - y0) * (H - PADT - PADB)


svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif" '
       f'font-size="12"><rect width="{W}" height="{H}" fill="#ffffff"/>',
       f'<text x="{PADL}" y="22" font-size="14" fill="#222">Phase 7 (test sets, wrist camera, 0.8 s): '
       f'HYDRA gain vs DROID forgetting, each seed</text>']
for t in np.arange(np.ceil(x0), x1, max(1, round((x1 - x0) / 8))):
    svg.append(f'<line x1="{px(t):.1f}" x2="{px(t):.1f}" y1="{PADT}" y2="{H - PADB}" stroke="#eee"/>'
               f'<text x="{px(t):.1f}" y="{H - PADB + 16}" text-anchor="middle" fill="#555">{t:g}</text>')
for t in np.arange(np.ceil(y0), y1, max(1, round((y1 - y0) / 8))):
    svg.append(f'<line x1="{PADL}" x2="{W - PADR}" y1="{py(t):.1f}" y2="{py(t):.1f}" stroke="#eee"/>'
               f'<text x="{PADL - 8}" y="{py(t) + 4:.1f}" text-anchor="end" fill="#555">{t:g}</text>')
svg.append(f'<line x1="{PADL}" x2="{W - PADR}" y1="{py(0):.1f}" y2="{py(0):.1f}" stroke="#999"/>')
svg.append(f'<line x1="{PADL}" x2="{W - PADR}" y1="{py(5):.1f}" y2="{py(5):.1f}" stroke="#999" '
           f'stroke-dasharray="4 4"/><text x="{W - PADR - 4}" y="{py(5) - 5:.1f}" text-anchor="end" '
           f'fill="#666">5% forgetting (H1 line)</text>')
svg.append(f'<text x="{(PADL + W - PADR) / 2}" y="{H - 18}" text-anchor="middle" fill="#222">HYDRA gain, % of '
           f'frozen error (higher is better)</text>')
svg.append(f'<text transform="translate(18 {(PADT + H - PADB) / 2}) rotate(-90)" text-anchor="middle" '
           f'fill="#222">DROID forgetting, % increase (lower is better)</text>')
for i, c in enumerate(ORDER):
    short = c.endswith("short")
    for x, y in zip(g[c], f[c]):
        if short:
            svg.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="5" fill="#fff" stroke="{COL[c]}" '
                       f'stroke-width="2"/>')
        else:
            svg.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="5" fill="{COL[c]}" stroke="#fff" '
                       f'stroke-width="2"/>')
    ly = PADT + 10 + i * 22
    mk = (f'<circle cx="{W - PADR + 20}" cy="{ly}" r="5" fill="#fff" stroke="{COL[c]}" stroke-width="2"/>' if short
          else f'<circle cx="{W - PADR + 20}" cy="{ly}" r="5" fill="{COL[c]}"/>')
    svg.append(mk + f'<text x="{W - PADR + 32}" y="{ly + 4}" fill="#222">{LABEL[c]}</text>')
svg.append("</svg>")
os.makedirs(os.path.join(R, "figs"), exist_ok=True)
open(os.path.join(R, "figs", "p7_gain_vs_forgetting.svg"), "w").write("\n".join(svg))

summary = {"frozen": {f"{k[0]}_{k[1]}_{k[2]}": v for k, v in frozen.items()},
           "gain_wrist_0.8s": g, "forget_wrist_0.8s": f, "kept_fraction": KEPT, "lr": LR,
           "verdicts": V, "table_md": table}
json.dump(summary, open(os.path.join(R, "p7_summary.json"), "w"), indent=1, default=bool)
print(table)
print()
for h in ("H1", "H2", "H3", "H4"):
    print(h, V[h]["verdict"], "|", V[h]["criterion"], "| per seed", V[h]["per_seed"], "| mean", V[h]["mean"])
print("gain mean", {c: round(gm[c], 2) for c in ORDER})
print("forget mean", {c: round(fm[c], 2) for c in ORDER})
