"""Draw the two figures of the paper with matplotlib.

Fig. 1 (fig1_triguard_pipeline)  schematic of the method; drawn from shapes, contains no data.
Fig. 2 (fig2_unseen_robustness)  (a) direction accuracy on each held-out perturbation family,
                                 (b) movement of the target axis against cross-axis leakage.

Input   outputs/paper/paper_numbers.json and outputs/metrics/cda_by_family.csv
Output  outputs/paper/figures/*.png (600 dpi, used in the paper) and *.pdf

Usage, from the repository root:  python analysis/paper_numbers.py
                                  python analysis/make_figures.py
Needs numpy, pandas and matplotlib.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "paper" / "figures"
TEXT_W = 7.16                                   # width of both IEEE columns in inches
INK, MUTED, GRID = "#191919", "#555555", "#d9d9d9"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#888888",
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    # No time stamp, so that the same data always gives the same file.
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=600)
    plt.close(fig)


def fig_pipeline():
    width, height = TEXT_W, 2.05
    blue, orange, green, grey, edge, gate = "#e3eefb", "#fdebdc", "#ddf3ea", "#efefef", "#333333", "#007a5a"
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=color, ec=edge, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", linespacing=1.2)

    def arrow(p, q, **style):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, shrinkA=0, shrinkB=0,
                                     **{"color": edge, "lw": 0.9} | style))

    # Inputs
    box(0.05, 1.42, 1.95, 0.52, "Human-rated system outputs\n$(x,\\ y;\\ M^{*}, S^{*}, F^{*})$", blue)
    box(0.05, 0.80, 1.95, 0.52, "Targeted counterfactuals $y \\rightarrow y'$\n(6 training families; 4 held out)", orange)
    box(0.05, 0.10, 1.95, 0.58, "Human axis-purity validation\n180 pairs $\\times$ 3 annotators $\\times$ 3 axes\n"
                                "$\\rightarrow$ gate and weight $w_p$", green)
    # Encoder and heads
    box(2.45, 0.86, 1.30, 0.98, "Shared cross-encoder\nDeBERTa-v3-base\n$h = f_\\theta(x, y)$", grey)
    heads = [(1.55, "Meaning head $M$", blue), (1.09, "Simplicity head $S$", orange), (0.63, "Fluency head $F$", green)]
    for y, text, color in heads:
        box(4.15, y, 1.05, 0.36, text, color)
        arrow((3.75, 1.35), (4.15, y + 0.18))
        ax.plot([5.20, 5.33], [y + 0.18] * 2, color=edge, lw=0.9)
    arrow((2.00, 1.68), (2.45, 1.62))
    arrow((2.00, 1.06), (2.45, 1.15))
    # Losses
    box(5.55, 1.50, 1.56, 0.44, "$\\mathcal{L}_{\\mathrm{human}}$: fit human ratings", "white")
    box(5.55, 0.98, 1.56, 0.44, "$\\mathcal{L}_{\\mathrm{dir}}$: damaged axis must drop", "white")
    box(5.55, 0.20, 1.56, 0.60, "$\\mathcal{L}_{\\mathrm{inv}}$: non-target axes stay\nstable, weighted by $w_p$", "white")
    ax.plot([5.33, 5.33], [0.50, 1.73], color=edge, lw=0.9)
    for y in (1.72, 1.20, 0.50):
        arrow((5.33, y), (5.55, y))
    arrow((2.00, 0.31), (5.55, 0.31), color=gate, ls=(0, (4, 2)), lw=1.2)
    ax.text(3.70, 0.35, "only families that pass the gate enter the invariance term",
            color=gate, ha="center", va="bottom", fontsize=8.5, style="italic")
    save(fig, "fig1_triguard_pipeline")


def fig_robustness():
    numbers = json.loads((ROOT / "outputs/paper/paper_numbers.json").read_text(encoding="utf-8"))
    cda = pd.read_csv(ROOT / "outputs/metrics/cda_by_family.csv")
    variants = [("V0", "V0 Base (single head)", "V0 single head", "#257de0"),
                ("V1", "V1 Multi-head (human only)", "V1 multi-head", "#f47230"),
                ("V2", "V2 + Directional CF", "V2 + directional", "#00b894"),
                ("V3", "V3 TriGuard (full)", "V3 TriGuard", "#f2a600")]
    families = [("numerical_alteration", "Numerical\nalteration (M)"),
                ("relation_reversal", "Relation\nreversal (M)$^{\\dagger}$"),
                ("technical_term_substitution", "Technical-term\nsubstitution (S)"),
                ("word_order_corruption", "Word-order\ncorruption (F)")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXT_W, 2.35), gridspec_kw={"width_ratios": [1.65, 1]})
    fig.subplots_adjust(left=0.075, right=0.99, top=0.90, bottom=0.215, wspace=0.22)

    # (a) one bar per variant and family; the dots are the three seeds
    for i, (_, label, short, color) in enumerate(variants):
        for j, (family, _) in enumerate(families):
            seeds = cda[(cda.metric == label) & (cda.perturbation_family == family)].sort_values("seed").cda.to_numpy()
            x = j + (i - 1.5) * 0.2
            a.bar(x, seeds.mean(), width=0.2, color=color, edgecolor="white", lw=1.0, zorder=3,
                  label=short if j == 0 else None)
            a.scatter(x + np.array([-0.045, 0, 0.045]), seeds, s=6, color=INK, lw=0, zorder=5)
    a.plot([-0.5, 3.45], [0.5, 0.5], color="#444444", lw=0.9, ls=(0, (4, 2)), zorder=4)
    a.text(3.47, 0.5, "chance", ha="left", va="center", fontsize=8.5, color=MUTED,
           bbox={"fc": "white", "ec": "none", "pad": 0.8}, zorder=4)
    a.set(xlim=(-0.5, 3.85), ylim=(0, 1.16), ylabel="Direction accuracy (CDA)", yticks=[0, 0.25, 0.5, 0.75, 1.0])
    a.set_xticks(range(4), [text for _, text in families])
    a.tick_params(axis="x", length=0)
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.02), frameon=False, handlelength=1.0,
             columnspacing=1.0, handletextpad=0.4, borderaxespad=0.1)
    a.set_title("(a) Direction accuracy on held-out families", loc="left", pad=4)

    # (b) response wanted (target axis) against response not wanted (other axes)
    top = 14.5
    b.plot([0, top], [0, top], color="#444444", lw=0.9, ls=(0, (4, 2)), zorder=1)
    b.text(9.0, 5.6, "equal movement", ha="left", va="center", fontsize=8.5, color=MUTED)
    b.plot([8.8, 6.9], [5.8, 6.7], color=MUTED, lw=0.6)
    place = {"V1": (0.75, -0.75, "left", "V0 and V1"), "V2": (-0.5, 0.85, "right", "V2 + directional"),
             "V3": (-1.2, 1.35, "center", "V3 TriGuard")}
    points = {}
    for v, _, _, color in variants:
        x = 1e3 * numbers["response"][v]["target_movement"]["est"]
        y = 1e3 * numbers["leakage"][v]["macro"]["mean"]
        points[v] = (x, y)
        b.scatter(x, y, s=60, color=color, edgecolor="white", lw=1.2, zorder=4)
        if v in place:
            dx, dy, ha, text = place[v]
            b.text(x + dx, y + dy, text, ha=ha, va="center", fontsize=8.5)
    b.add_patch(FancyArrowPatch(points["V2"], points["V3"], arrowstyle="-|>", mutation_scale=9, color="#777777",
                                lw=1.0, shrinkA=6, shrinkB=6, zorder=3))
    b.set(xlim=(0, top), ylim=(0, top), xticks=[0, 5, 10], yticks=[0, 5, 10],
          xlabel="Movement of target axis ($\\times 10^{-3}$)", ylabel="Leakage ($\\times 10^{-3}$)")
    b.grid(color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.set_title("(b) Target movement vs. leakage", loc="left", pad=4)
    save(fig, "fig2_unseen_robustness")


if __name__ == "__main__":
    fig_pipeline()
    fig_robustness()
    print(f"Figures written to {OUT.relative_to(ROOT)}")
