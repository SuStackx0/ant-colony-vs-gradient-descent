"""
The race: ACO swarm + pheromone field vs. the three GD walkers, animated on the
SAME landscape, saved as a GIF (Pillow writer -- no ffmpeg needed).

Each frame advances every algorithm by the same *fraction of its run*, so ACO
(150 steps) and GD (400 steps) start and finish together and you can watch who
reaches the minimum first and who gets stranded. Steps are not equal compute
(see the report), so the on-screen clock is "fraction of run", and a live
readout shows each algorithm's best loss so far.

Rendered elements:
  - landscape as a faint viridis contour (the terrain)
  - pheromone field as a translucent hot overlay (the colony's shared memory)
  - ants as vermillion dots
  - three GD trajectories as colored trails with leading dots
  - white star = true global minimum
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import LogNorm

from src.landscapes import all_landscapes
from src.gd import make_gd, GD_ALGOS
from src.aco import ACO
from viz.style import apply_rc, COLORS, LABELS, INK, MUTED

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG, exist_ok=True)

ACO_STEPS = 150
GD_STEPS = 400
FRAMES = 100
GIF_DPI = 80  # keep GIFs a reasonable size; stills are saved at full dpi

# Per-landscape seed + GD start chosen to give a clear, representative race
# (GD getting stuck on the multimodal ones; the valley crawl on Rosenbrock).
RACE_SETUP = {
    "sphere":     dict(seed=3,  start=(-4.2, 3.8)),
    "rastrigin":  dict(seed=5,  start=(3.7, -3.3)),
    "ackley":     dict(seed=11, start=(3.4, 3.1)),
    "rosenbrock": dict(seed=8,  start=(-1.6, 2.6)),
}


def build_runs(L):
    cfg = RACE_SETUP[L.key]
    seed = cfg["seed"]
    x0 = np.array(cfg["start"], dtype=float)
    x0 = L.clip(x0)

    aco = ACO(L, n_ants=40, grid=100, max_steps=ACO_STEPS)
    aco_traj = aco.run(rng=np.random.default_rng(seed + 7),
                       record_full=True, snapshot_every=1)

    gd_trajs = {}
    for algo in GD_ALGOS:
        opt = make_gd(algo, L, max_steps=GD_STEPS)
        gd_trajs[algo] = opt.run(x0.copy(), rng=np.random.default_rng(seed + 1))
    return aco, aco_traj, gd_trajs


def make_race_gif(L, save_still=True):
    apply_rc()
    aco, aco_traj, gd_trajs = build_runs(L)
    (xmn, xmx), (ymn, ymx) = L.bounds

    ants_hist = aco_traj.meta["ants_history"]  # list of (n,2)
    phero_hist = aco_traj.meta["phero_history"]
    n_aco = len(ants_hist)
    gd_pos = {a: gd_trajs[a].positions_arr for a in GD_ALGOS}
    gd_best = {a: np.minimum.accumulate(gd_trajs[a].losses_arr) for a in GD_ALGOS}
    aco_best = aco_traj.losses_arr  # already best-so-far
    n_gd = len(next(iter(gd_pos.values())))

    fig, ax = plt.subplots(figsize=(7.6, 7.4))

    # --- static terrain ---
    X, Y, Z = L.grid(300)
    Zp = Z - Z.min() + 1e-3
    ax.contourf(X, Y, Zp, levels=24, cmap="Greys", norm=LogNorm(), alpha=0.55)
    ax.contour(X, Y, Zp, levels=10, colors=MUTED, linewidths=0.3, alpha=0.5)
    gx, gy = L.global_min
    ax.plot(gx, gy, marker="*", color="white", markersize=20,
            markeredgecolor="black", markeredgewidth=1.0, zorder=8)

    # --- dynamic: pheromone overlay ---
    phero_img = ax.imshow(np.zeros((aco.G, aco.G, 4)), origin="lower",
                          extent=[xmn, xmx, ymn, ymx], zorder=2,
                          interpolation="bilinear", aspect="auto")
    hot = matplotlib.colormaps["hot"]

    # --- dynamic: ants ---
    ants_scat = ax.scatter([], [], s=26, c=COLORS["aco"], edgecolors="white",
                           linewidths=0.4, zorder=6, label=LABELS["aco"])

    # --- dynamic: GD trails + heads ---
    gd_lines, gd_heads = {}, {}
    for a in GD_ALGOS:
        (ln,) = ax.plot([], [], color=COLORS[a], lw=2.0, zorder=4,
                        label=LABELS[a], alpha=0.95)
        (hd,) = ax.plot([], [], marker="o", color=COLORS[a], markersize=8,
                        markeredgecolor="white", markeredgewidth=0.6, zorder=5)
        gd_lines[a] = ln
        gd_heads[a] = hd

    ax.set_xlim(xmn, xmx); ax.set_ylim(ymn, ymx)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.grid(False)
    ax.legend(loc="upper right", fontsize=8, labelcolor=INK,
              facecolor="white", framealpha=0.7, frameon=True)
    readout = ax.text(0.015, 0.985, "", transform=ax.transAxes, va="top",
                      ha="left", fontsize=8.5, family="monospace", color=INK,
                      bbox=dict(boxstyle="round", fc="white", ec=MUTED, alpha=0.75))

    # pheromone normalization uses the whole run's max so intensity is comparable
    pmax = max(p.max() for p in phero_hist)

    def phero_rgba(P):
        norm = np.clip(P / (pmax + 1e-12), 0, 1)
        rgba = hot(np.clip(norm * 1.1, 0, 1))
        rgba[..., 3] = np.clip(norm ** 0.55, 0, 1) * 0.8  # translucent by strength
        return rgba

    def frac_to_idx(f, n):
        return int(round(f / (FRAMES - 1) * (n - 1)))

    def update(f):
        ai = frac_to_idx(f, n_aco)
        gi = frac_to_idx(f, n_gd)
        phero_img.set_data(phero_rgba(phero_hist[ai]))
        ants_scat.set_offsets(ants_hist[ai])
        for a in GD_ALGOS:
            P = gd_pos[a][: gi + 1]
            gd_lines[a].set_data(P[:, 0], P[:, 1])
            gd_heads[a].set_data([P[-1, 0]], [P[-1, 1]])
        frac = f / (FRAMES - 1)
        lines = [f"progress: {frac*100:5.1f}% of run",
                 f"ACO best     : {aco_best[ai]:8.3f}"]
        for a in GD_ALGOS:
            lines.append(f"{LABELS[a]:12s}: {gd_best[a][gi]:8.3f}")
        readout.set_text("\n".join(lines))
        ax.set_title(f"{L.name}  —  ACO swarm vs gradient descent", fontsize=12)
        return [phero_img, ants_scat, readout, *gd_lines.values(), *gd_heads.values()]

    anim = animation.FuncAnimation(fig, update, frames=FRAMES, blit=False)
    out = os.path.join(FIG, f"race_{L.key}.gif")
    anim.save(out, writer=animation.PillowWriter(fps=14), dpi=GIF_DPI)
    plt.close(fig)
    print("wrote", out)

    if save_still:
        # a representative still ~70% through the run for the report
        apply_rc()
        make_still(L, aco, aco_traj, gd_trajs, frac=0.72)


def make_still(L, aco, aco_traj, gd_trajs, frac=0.72):
    (xmn, xmx), (ymn, ymx) = L.bounds
    ants_hist = aco_traj.meta["ants_history"]
    phero_hist = aco_traj.meta["phero_history"]
    ai = int(round(frac * (len(ants_hist) - 1)))
    gi = int(round(frac * (len(gd_trajs[GD_ALGOS[0]].positions_arr) - 1)))

    fig, ax = plt.subplots(figsize=(7.0, 6.8))
    X, Y, Z = L.grid(300)
    Zp = Z - Z.min() + 1e-3
    ax.contourf(X, Y, Zp, levels=24, cmap="Greys", norm=LogNorm(), alpha=0.55)
    gx, gy = L.global_min
    ax.plot(gx, gy, marker="*", color="white", markersize=20,
            markeredgecolor="black", markeredgewidth=1.0, zorder=8)

    P = phero_hist[ai]
    pmax = max(p.max() for p in phero_hist)
    norm = np.clip(P / (pmax + 1e-12), 0, 1)
    rgba = matplotlib.colormaps["hot"](np.clip(norm * 1.1, 0, 1))
    rgba[..., 3] = np.clip(norm ** 0.55, 0, 1) * 0.8
    ax.imshow(rgba, origin="lower", extent=[xmn, xmx, ymn, ymx], zorder=2,
              interpolation="bilinear", aspect="auto")
    ax.scatter(ants_hist[ai][:, 0], ants_hist[ai][:, 1], s=26, c=COLORS["aco"],
               edgecolors="white", linewidths=0.4, zorder=6, label=LABELS["aco"])
    for a in GD_ALGOS:
        Pg = gd_trajs[a].positions_arr[: gi + 1]
        ax.plot(Pg[:, 0], Pg[:, 1], color=COLORS[a], lw=2.0, zorder=4, label=LABELS[a])
        ax.plot(Pg[-1, 0], Pg[-1, 1], marker="o", color=COLORS[a], markersize=8,
                markeredgecolor="white", markeredgewidth=0.6, zorder=5)
    ax.set_xlim(xmn, xmx); ax.set_ylim(ymn, ymx)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.grid(False)
    ax.set_title(f"{L.name}\n(snapshot at {frac*100:.0f}% of run)", fontsize=11)
    ax.legend(loc="upper right", fontsize=8, labelcolor=INK,
              facecolor="white", framealpha=0.7, frameon=True)
    out = os.path.join(FIG, f"still_{L.key}.png")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    for L in all_landscapes():
        make_race_gif(L)
