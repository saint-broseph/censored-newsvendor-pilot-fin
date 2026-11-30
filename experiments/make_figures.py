"""Draw the figures from results/*.json into figures/ (PDF for the note, PNG for the README)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import config as C  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e8e7e3", "#a9a8a2"
BLUE, ORANGE, AQUA, LIGHTBLUE = "#2a78d6", "#eb6834", "#1baf7a", "#86b6ef"   # with forecast, no forecast, naive

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.8,
    "lines.markersize": 4.5, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 220,
    "pdf.fonttype": 42,
})
PCT = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%")


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def fig_setup():
    """Demand, the observable boundary, and where each robust order lands."""
    nz = load("value_vs_noise")
    p, lam, M = C.P_TRUE, C.LAM, C.M
    q_sig = next(r["q"] for r in nz["rows"] if r["sigma"] == C.SIGMA)
    fig, ax = plt.subplots(figsize=(6.5, 2.5))
    y = np.arange(M + 1)
    ax.bar(y[:lam], p[:lam], width=0.8, color=LIGHTBLUE, label="seen in sales (identified)")
    ax.bar(y[lam:], p[lam:], width=0.8, color="none", edgecolor=AXIS, linewidth=0.7, hatch="////",
           label=f"hidden by stockouts (only the total, {p[lam:].sum():.2f}, is known)")
    for x, lab, col, ls in ((lam, f"largest past order λ = {lam}", INK2, (0, (3, 2))),
                            (C.Q_STAR, f"optimal order q* = {C.Q_STAR}", INK, "-"),
                            (q_sig, f"robust order, with forecast: {q_sig:.1f}", BLUE, "-"),
                            (nz["no_forecast"]["q"], f"robust order, no forecast: {nz['no_forecast']['q']:.1f}", ORANGE, "-")):
        ax.axvline(x, color=col, lw=1.3, ls=ls, label=lab)
    ax.set_ylim(0, p.max() * 1.12)
    ax.set_xlim(-1, M + 1)
    ax.set_xlabel("Demand in a period, y")
    ax.set_ylabel("Probability")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, handlelength=1.6, columnspacing=1.2)
    save(fig, "fig1_setup")


def fig_noise():
    nz = load("value_vs_noise")
    rows = [r for r in nz["rows"] if r["sigma"] > 0]
    x = [r["sigma"] / C.SD for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for ax, key, title in ((axes[0], "cert_pct", "(a) Guaranteed worst case"),
                           (axes[1], "true_pct", "(b) Actual excess cost")):
        ax.plot(x, [r[key] for r in rows], "-o", color=BLUE, ms=3.2, label="robust, with forecast")
        ref = nz["no_forecast"][key]
        ax.axhline(ref, color=ORANGE, ls=(0, (4, 2)), lw=1.3, label="robust, no forecast")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.axvline(1, color=AXIS, lw=1)
        ax.set_xlabel("Forecast noise σ / sd(demand)")
        ax.set_title(title)
        ax.yaxis.set_major_formatter(PCT)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Excess cost over the optimum")
    axes[0].text(1.1, 62, "noise = demand sd", fontsize=7, color=INK2, rotation=90, va="center")
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.05, 60)
    axes[1].yaxis.set_major_formatter(PCT)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=2.0)
    fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    save(fig, "fig2_value_vs_noise")


def fig_finite():
    res = load("finite_sample")["results"]
    pols = (("naive_pct", AQUA, "treat sales as demand"), ("nosig_pct", ORANGE, "robust, no forecast"),
            ("sig_pct", BLUE, "robust, with forecast"))
    ns = ("250", "1000", "4000")
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    for gi, n in enumerate(ns):
        rows = res[n]
        for pi, (key, col, lab) in enumerate(pols):
            vals = np.clip([r[key] for r in rows], 0.003, None)
            pos = gi + (pi - 1) * 0.26
            bp = ax.boxplot(vals, positions=[pos], widths=0.2, whis=(5, 95), showfliers=False,
                            patch_artist=True, medianprops={"color": INK, "lw": 1.2})
            for b in bp["boxes"]:
                b.set(facecolor=col, alpha=0.85, edgecolor=col, lw=0.8)
            for part in ("whiskers", "caps"):
                for b in bp[part]:
                    b.set(color=col, lw=1)
            if np.subtract(*np.percentile(vals, [75, 25])) < 1e-9:   # (almost) constant: draw it as a bar
                ax.plot([pos - 0.1, pos + 0.1], [np.median(vals)] * 2, color=col, lw=3.5, solid_capstyle="butt")
            if gi == 0:
                ax.plot([], [], "s", color=col, label=lab, ms=6)
    ax.set_xticks(range(len(ns)), [f"n = {int(n):,}" for n in ns])
    ax.set_yscale("log")
    ax.set_ylim(0.002, 100)
    ax.yaxis.set_major_formatter(PCT)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Periods of sales history")
    ax.set_ylabel("Excess cost over the optimum")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    save(fig, "fig3_finite_sample")


if __name__ == "__main__":
    fig_setup()
    fig_noise()
    fig_finite()
    print("figures written to", FIG)
