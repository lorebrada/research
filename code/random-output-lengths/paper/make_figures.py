"""Figures of the paper (PDF, in this folder) and of the post (PNG, in ../post) from ../results.

    python make_figures.py

Plain matplotlib: the paper figures use 9/8/7 pt text at the paper's text width (6.4 in);
the post figures use the publication's house style (8.6 x 4.7 in, 190 dpi, its palette).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
POST = HERE.parent / "post"

# house palette of the publication
RED, GOLD, TEAL, INK, PAPER = "#bb3b28", "#b0822e", "#23756e", "#1a1a17", "#f6f1e7"
SLATE, PLUM, GRID = "#4d5d7d", "#7a4763", "#d8cdb6"
FAMILY_COLOR = {"gamma": TEAL, "lognormal": SLATE, "weibull": GOLD, "uniform": PLUM}
# the paper and the repository page use the plainer palette of the earlier papers
BLUE, ORANGE, GREEN, PURPLE, BLACK = "#2a6fdb", "#e8603c", "#2e9e6b", "#8e5bb5", "#222222"
PAPER_FAMILY_COLOR = {"gamma": BLUE, "lognormal": GREEN, "weibull": ORANGE, "uniform": PURPLE}


def colors(house):
    """(family colors, stable color, unstable color, ink, accent list) for the two styles."""
    if house:
        return FAMILY_COLOR, TEAL, RED, INK, [GOLD, TEAL, PLUM]
    return PAPER_FAMILY_COLOR, BLUE, ORANGE, BLACK, [ORANGE, BLUE, PURPLE]
FAMILY_LABEL = {"gamma": "gamma", "lognormal": "lognormal", "weibull": "Weibull", "uniform": "uniform"}
TRACE_LABEL = {"azure-conv": "Azure conversation", "azure-code": "Azure code", "burstgpt-chatgpt": "BurstGPT ChatGPT",
               "burstgpt-gpt4": "BurstGPT GPT-4", "mooncake-conversation": "Mooncake conversation",
               "mooncake-toolagent": "Mooncake tool/agent", "servegen-offline-d": "ServeGen batch d (cap)",
               "servegen-offline-e": "ServeGen batch e",
               "servegen-offline-f": "ServeGen batch f (narrow mode)"}


def load(name):
    return json.load(open(RES / name))


def paper_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "axes.grid": True, "grid.color": "#e4e4e4", "grid.linewidth": 0.6,
        "axes.titlelocation": "left", "axes.titleweight": "regular", "savefig.dpi": 400,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
        "text.color": "black", "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})


def post_style():
    plt.rcParams.update({
        "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11,
        "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular", "savefig.dpi": 190, "savefig.bbox": "tight"})


def plain_log(ax, axis="y"):
    fmt = FuncFormatter(lambda v, _: f"{v:g}" if v < 1e4 else f"{v / 1000:g}k")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def phase(ax, house=False):
    fam_c, _, _, ink, _ = colors(house)
    fam = load("families.json")
    cv = np.linspace(0.02, 0.6, 400)
    rule = 1 / (2 * math.pi ** 2 * cv ** 2) - 0.5
    ok = rule > 0.01
    ax.plot(cv[ok], rule[ok], ls=(0, (4, 3)), color=ink, lw=1.0 if not house else 1.3, label="rule of thumb", zorder=1)
    for f, pts in fam["curves"].items():
        x = np.array([p["cv"] for p in pts])
        y = np.array([p["kappa_star"] for p in pts])
        keep = y > 0.01
        ax.plot(x[keep], y[keep], color=fam_c[f], lw=1.6 if not house else 2.2, label=FAMILY_LABEL[f], zorder=2)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 300)
    ax.set_xlim(0, 0.62)
    plain_log(ax)
    ax.set_xlabel("coefficient of variation of the output length")
    ax.set_ylabel("critical mean prompt / mean output")
    ax.text(0.40, 25, "stable", color=ink, alpha=0.7, style="italic")
    ax.text(0.03, 0.02, "unstable", color=ink, alpha=0.7, style="italic")
    ax.legend(loc="upper right")


def sweep(axes, house=False):
    S = load("sim_sweep.json")
    acc = colors(house)[4]
    cmap = {(0.25, 4): acc[0], (1.0, 4): acc[1], (4.0, 4): acc[2], (1.0, 40): acc[1]}
    for key in [(0.25, 4), (1.0, 4), (4.0, 4), (1.0, 40)]:
        rows = [r for r in S["runs"] if (r["kappa"], r["x_star_target"]) == key]
        rows.sort(key=lambda r: r["cv"])
        x = [r["cv"] for r in rows]
        ls = "-" if key[1] == 4 else (0, (3, 2))
        lab = rf"$\kappa = {key[0]:g}$" + ("" if key[1] == 4 else r", 10$\times$ memory")
        mk = "o" if key[1] == 4 else None
        axes[0].plot(x, [r["restart"]["throughput_ratio"] for r in rows], color=cmap[key], ls=ls, marker=mk,
                     ms=3 if not house else 4, lw=1.3, label=lab)
        axes[1].plot(x, [r["resume"]["recompute_per_decoded"] for r in rows], color=cmap[key], ls=ls, marker=mk,
                     ms=3 if not house else 4, lw=1.3, label=lab)
        if key[1] == 4:
            for ax in axes:
                ax.axvline(rows[0]["critical_cv"], color=cmap[key], lw=0.8, ls=":")
    axes[0].set_ylabel("throughput / fluid optimum")
    axes[1].set_ylabel("recomputed tokens per decoded token")
    for ax in axes:
        ax.set_xlabel("coefficient of variation of the output length")
        ax.set_xlim(-0.02, 1.02)
    axes[0].set_ylim(0.58, 1.02)
    axes[1].set_ylim(-0.025, 0.6)
    axes[1].legend(loc="upper right")


def traces(ax, house=False):
    _, c_st, c_un, ink, _ = colors(house)
    T = {r["name"]: r for r in load("traces.json")["traces"]}
    xmax = 3e4
    lo, hi = 1, 3e4
    ax.plot([lo, hi], [lo, hi], color=ink, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.fill_between([lo, hi], [lo, hi], [hi, hi], color=c_st, alpha=0.06, lw=0, zorder=0)
    ax.text(1.3, 120, "above the diagonal: stable", color=c_st, ha="left", va="bottom")
    ax.text(2.0e3, 60, "unstable", color=c_un, ha="left", va="bottom")
    place = {"azure-conv": (1.25, 1.12, "left", "center"), "azure-code": (1.25, 1.0, "left", "center"),
             "burstgpt-chatgpt": (1.25, 0.86, "left", "center"), "burstgpt-gpt4": (1.0, 0.70, "center", "center"),
             "mooncake-conversation": (1.25, 1.0, "left", "center"), "mooncake-toolagent": (1.25, 0.86, "left", "center"),
             "servegen-offline-d": (1.25, 0.9, "left", "center"), "servegen-offline-e": (0.85, 0.80, "right", "top"),
             "servegen-offline-f": (1.2, 0.78, "left", "center")}
    for n, r in T.items():
        p = r["critical_prompt"]
        x = xmax * 0.7 if p == math.inf else p
        stable = r["stable_joint"]
        c = c_st if stable else c_un
        ax.scatter([x], [r["mean_prompt"]], s=36 if not house else 60, color=c, marker="o" if stable else "^",
                   zorder=3, edgecolor="none")
        dx, dy, ha, va = place[n]
        label = TRACE_LABEL[n]
        if p == math.inf:
            label = "ServeGen batch e\n(fixed 5 tokens, critical prompt " + r"$\infty$" + ")"
        ax.text(x * dx, r["mean_prompt"] * dy, label, color=c, ha=ha, va=va, fontsize=7 if not house else 10)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, xmax)
    ax.set_ylim(40, 3e4)
    plain_log(ax, "x")
    plain_log(ax, "y")
    ax.set_xlabel("critical mean prompt of the output-length law (tokens)")
    ax.set_ylabel("mean prompt (tokens)")


def main():
    POST.mkdir(exist_ok=True)
    # paper ------------------------------------------------------------------
    paper_style()
    # Methods: fig_phase.pdf
    # 1. For each family (gamma, lognormal, Weibull, uniform) with mean one, 29 to 30 coefficients of
    #    variation from 0.03 to 0.6 were turned into output-length laws round(1000 X) (exp_families.py).
    # 2. The critical mean prompt of each law was computed from the boundary curve R(e^{i theta}) of
    #    Proposition 3 and divided by the mean output length.
    # 3. Curves end where the law becomes stable with empty prompts (ratio at or below 0.01 is not drawn).
    # 4. The dashed curve is the rule 1/(2 pi^2 CV^2) - 1/2; the ratio axis is logarithmic.
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    phase(ax)
    fig.savefig(HERE / "fig_phase.pdf")
    plt.close(fig)
    # Methods: fig_sweep.pdf
    # 1. Output lengths gamma with mean 200 and the coefficient of variation on the axis; prompts fixed at
    #    kappa times 200 tokens; memory sized for about 4 (solid) or 40 (dashed) admissions per iteration.
    # 2. Each point averages two simulator runs of 250,000 iterations, the first 50,000 discarded.
    # 3. Left: completions per iteration over the fluid optimum M / E[g] when evicted requests restart.
    # 4. Right: prompt and generated tokens recomputed on readmission per decoded token, when evicted
    #    requests keep their tokens. Dotted lines: critical CV of the fluid criterion for each kappa.
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
    sweep(axes)
    fig.tight_layout()
    fig.savefig(HERE / "fig_sweep.pdf")
    plt.close(fig)
    # Methods: fig_traces.pdf
    # 1. For each public trace, the critical mean prompt of its empirical output-length law (prompts taken
    #    independent of outputs) from the boundary curve; trace e has a single output length, so its
    #    critical prompt is infinite and its point sits at the right edge.
    # 2. Against it, the trace's mean prompt; above the diagonal the independent-prompt law is stable.
    # 3. Marker and color give the certified verdict for the joint law of prompt and output
    #    (zeros of G in the unit disk): circles stable, triangles unstable. Both axes are logarithmic.
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    traces(ax)
    fig.savefig(HERE / "fig_traces.pdf")
    fig.savefig(HERE / "fig_traces_site.png", dpi=200)     # the figure of the repository page
    plt.close(fig)
    # post -------------------------------------------------------------------
    post_style()
    # Methods: post/fig_phase.png, post/fig_traces.png, post/fig_sweep.png
    # 1. The same data and steps as fig_phase.pdf, fig_traces.pdf and fig_sweep.pdf above,
    #    drawn in the house style of the publication at 8.6 x 4.7 inches.
    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    phase(ax, house=True)
    ax.set_title("How much prompt you need, by output-length spread (mean output 1,000 tokens)")
    fig.savefig(POST / "fig_phase.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    traces(ax, house=True)
    ax.set_title("Nine public traces: interactive traffic is stable, the three batch jobs are not")
    fig.savefig(POST / "fig_traces.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.7))
    sweep(axes, house=True)
    axes[0].set_title("Restart: lost throughput")
    axes[1].set_title("Recompute: wasted prefill")
    fig.tight_layout()
    fig.savefig(POST / "fig_sweep.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
