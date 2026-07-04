"""
Static figures:
  - landscape contour maps (one panel per landscape) with global minimum marked
  - convergence curves: mean best-loss vs step, one panel per landscape, all algos
  - summary bars: success rate and compute-to-converge across landscapes
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from src.landscapes import all_landscapes, LANDSCAPES
from viz.style import apply_rc, COLORS, LABELS, ALGO_ORDER, MUTED, INK

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "results", "figures")
DATA = os.path.join(ROOT, "results", "data")
os.makedirs(FIG, exist_ok=True)


def contour_panels():
    apply_rc()
    Ls = all_landscapes()
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    for ax, L in zip(axes, Ls):
        X, Y, Z = L.grid(300)
        # log-scaled fill reveals both the deep funnel and the shallow ripples
        zmin = Z.min()
        Zp = Z - zmin + 1e-3
        cs = ax.contourf(X, Y, Zp, levels=30, cmap="viridis", norm=LogNorm())
        ax.contour(X, Y, Zp, levels=12, colors="white", linewidths=0.3, alpha=0.4)
        gx, gy = L.global_min
        ax.plot(gx, gy, marker="*", color="white", markersize=16,
                markeredgecolor="black", markeredgewidth=0.8, zorder=5,
                label="global min")
        ax.set_title(L.name, fontsize=11)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.grid(False)
    axes[0].legend(loc="upper right", fontsize=8, labelcolor=INK)
    fig.suptitle("The four loss landscapes (log-scaled fill; ★ = global minimum)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p = os.path.join(FIG, "landscapes.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print("wrote", p)


def convergence_panels():
    apply_rc()
    curves = np.load(os.path.join(DATA, "curves.npz"))
    Ls = list(LANDSCAPES.keys())
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, lkey in zip(axes.ravel(), Ls):
        lname = LANDSCAPES[lkey]().name
        floor = 1e-7
        for algo in ALGO_ORDER:
            key = f"{lkey}__{algo}__mean"
            if key not in curves:
                continue
            mean = curves[key]
            # normalize the x-axis to "fraction of run" so ACO (150 steps) and
            # GD (400 steps) overlay on a common progress axis
            x = np.linspace(0, 1, len(mean))
            y = np.clip(mean, floor, None)
            ax.plot(x, y, color=COLORS[algo], lw=2.2, label=LABELS[algo])
        ax.set_yscale("log")
        ax.set_ylim(bottom=floor)
        ax.set_title(lname, fontsize=11)
        ax.set_xlabel("fraction of run")
        ax.set_ylabel("best loss so far (log)")
    axes.ravel()[0].legend(loc="upper right", fontsize=9, labelcolor=INK)
    fig.suptitle("Convergence: best loss found vs. run progress (mean of 30 trials)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p = os.path.join(FIG, "convergence.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print("wrote", p)


def _read_table():
    import csv
    with open(os.path.join(DATA, "results_table.csv")) as f:
        return list(csv.DictReader(f))


def summary_bars():
    apply_rc()
    rows = _read_table()
    Ls = list(LANDSCAPES.keys())
    lnames = [LANDSCAPES[k]().name.split(" (")[0] for k in Ls]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    n = len(ALGO_ORDER)
    w = 0.8 / n
    xpos = np.arange(len(Ls))

    # --- success rate ---
    for i, algo in enumerate(ALGO_ORDER):
        vals = []
        for lkey in Ls:
            r = next(r for r in rows if r["landscape"] == lkey and r["algo"] == algo)
            vals.append(float(r["success_rate"]) * 100)
        ax1.bar(xpos + i * w - 0.4 + w / 2, vals, w, color=COLORS[algo],
                label=LABELS[algo])
    ax1.set_ylabel("success rate  (% reached global basin)")
    ax1.set_title("Escaping to the global minimum")
    ax1.set_xticks(xpos); ax1.set_xticklabels(lnames, fontsize=9)
    ax1.set_ylim(0, 105)
    ax1.legend(fontsize=8, labelcolor=INK)
    ax1.grid(axis="x", visible=False)

    # --- compute to converge (log) ---
    for i, algo in enumerate(ALGO_ORDER):
        vals = []
        for lkey in Ls:
            r = next(r for r in rows if r["landscape"] == lkey and r["algo"] == algo)
            v = r["fevals_to_converge_mean"]
            vals.append(float(v) if v not in ("", "None", None) else np.nan)
        ax2.bar(xpos + i * w - 0.4 + w / 2, vals, w, color=COLORS[algo],
                label=LABELS[algo])
    ax2.set_yscale("log")
    ax2.set_ylabel("function evals to reach global basin (log)")
    ax2.set_title("Compute cost of getting there  (missing bar = never got there)")
    ax2.set_xticks(xpos); ax2.set_xticklabels(lnames, fontsize=9)
    ax2.legend(fontsize=8, labelcolor=INK)
    ax2.grid(axis="x", visible=False)

    fig.suptitle("ACO vs GD: who escapes, and what it costs",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(FIG, "summary_bars.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    contour_panels()
    convergence_panels()
    summary_bars()
