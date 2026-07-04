"""
Experiment harness: run every algorithm N times on every landscape, log full
trajectories, and produce a results table + summary statistics.

Metrics tracked per run:
  - best_loss          : best loss the optimizer ever found (what you'd return)
  - dist_to_min        : distance from that best point to the true global min
  - success            : dist_to_min < per-landscape tolerance (i.e. reached the
                         global basin -- for multimodal landscapes this IS the
                         "escaped the local minima" flag)
  - steps_to_converge  : first step whose running-best reached the global basin
  - fevals_to_converge : compute spent to get there (honest cross-algo cost)
  - total_fevals       : total compute for the whole run

Fairness: within a trial all algorithms share one seed. The three GD variants
share the same random start point (so we compare optimizers, not luck of the
start). ACO scatters its swarm from that same seed.

Steps are NOT directly comparable across ACO and GD (one ACO step does dozens of
loss evals; one GD step does one gradient eval), so we report BOTH steps and
fevals and lean on fevals for the real compute comparison.
"""
import sys, os, json, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.landscapes import all_landscapes, LANDSCAPES
from src.gd import make_gd, GD_ALGOS, GD_LABELS
from src.aco import ACO, ACO_LABEL
from src.hybrid import HybridACOGD, HYBRID_LABEL

# ---- config ---------------------------------------------------------------
N_TRIALS = 30
GD_STEPS = 400
ACO_STEPS = 150
BASE_SEED = 12345

ALGOS = ["aco"] + GD_ALGOS + ["hybrid"]
ALGO_LABELS = {"aco": ACO_LABEL, **GD_LABELS, "hybrid": HYBRID_LABEL}

# "reached the global basin" distance tolerance, per landscape.
# Rastrigin's local minima sit ~1.0 apart, so <0.5 means genuinely in the
# central (global) basin, not an adjacent trap.
TOL = {
    "sphere": 0.3,
    "rastrigin": 0.5,
    "ackley": 0.5,
    "rosenbrock": 0.5,
}

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "results", "data")
os.makedirs(DATA, exist_ok=True)


def wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for a binomial proportion k/n.
    More honest than a bare percentage at N=30 (and unlike the normal
    approximation it stays inside [0,1] at the 0% / 100% extremes). No scipy
    needed -- z=1.96 is hard-coded for 95%."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def running_best_dist(positions, gmin):
    """distance-to-global-min of the running-best-loss point, per step."""
    positions = np.asarray(positions)
    d = np.linalg.norm(positions - np.asarray(gmin), axis=1)
    return d  # positions already store best-so-far for ACO; for GD see below


def analyze_gd(traj, L):
    P = traj.positions_arr
    losses = traj.losses_arr
    gmin = np.array(L.global_min)
    tol = TOL[L.key]
    # running best point (min loss so far) and its distance to the true min
    best_idx = np.minimum.accumulate(np.where(losses[:, None] <= losses[None, :], 1, 0))  # unused
    # simpler: track running argmin
    run_best = np.inf
    run_best_pos = P[0]
    dists = np.empty(len(losses))
    best_loss = np.inf
    step_conv = None
    for i in range(len(losses)):
        if losses[i] < run_best:
            run_best = losses[i]
            run_best_pos = P[i]
        d = np.linalg.norm(run_best_pos - gmin)
        dists[i] = d
        if step_conv is None and d < tol:
            step_conv = i
    best_loss = float(np.min(losses))
    bi = int(np.argmin(losses))
    best_pos = P[bi]
    dist_to_min = float(np.linalg.norm(best_pos - gmin))
    fevals_per_step = traj.fevals / (len(losses))
    return dict(
        best_loss=best_loss,
        dist_to_min=dist_to_min,
        success=bool(dist_to_min < tol),
        steps_to_converge=(int(step_conv) if step_conv is not None else None),
        fevals_to_converge=(float(step_conv * fevals_per_step) if step_conv is not None else None),
        total_fevals=int(traj.fevals),
        n_steps=len(losses),
        best_curve=np.minimum.accumulate(losses).tolist(),
    )


def analyze_aco(traj, L):
    # ACO trajectory already stores best-so-far pos + loss per step
    P = traj.positions_arr
    losses = traj.losses_arr  # already monotone best-so-far
    gmin = np.array(L.global_min)
    tol = TOL[L.key]
    dists = np.linalg.norm(P - gmin, axis=1)
    step_conv = None
    idx = np.where(dists < tol)[0]
    if len(idx):
        step_conv = int(idx[0])
    best_loss = float(losses[-1])
    dist_to_min = float(dists[-1])
    fevals_per_step = traj.fevals / len(losses)
    return dict(
        best_loss=best_loss,
        dist_to_min=dist_to_min,
        success=bool(dist_to_min < tol),
        steps_to_converge=step_conv,
        fevals_to_converge=(float(step_conv * fevals_per_step) if step_conv is not None else None),
        total_fevals=int(traj.fevals),
        n_steps=len(losses),
        best_curve=losses.tolist(),
    )


def main():
    all_runs = []
    curves = {}  # (landscape, algo) -> list of best_curves

    for L in all_landscapes():
        (xmn, xmx), (ymn, ymx) = L.bounds
        print(f"\n### Landscape: {L.name}")
        for trial in range(N_TRIALS):
            # NOTE: don't use hash(L.key) here -- Python salts str hashing per
            # process (PYTHONHASHSEED), so that would make "reproducible" runs
            # silently non-reproducible. Use the landscape's fixed position in
            # the ordered LANDSCAPES dict instead.
            seed = BASE_SEED + trial * 1000 + list(LANDSCAPES).index(L.key) * 101
            rng = np.random.default_rng(seed)
            # shared random start point for the GD variants this trial
            x0 = np.array([rng.uniform(xmn, xmx), rng.uniform(ymn, ymx)])

            # --- GD variants ---
            for algo in GD_ALGOS:
                opt = make_gd(algo, L, max_steps=GD_STEPS)
                traj = opt.run(x0.copy(), rng=np.random.default_rng(seed + 1))
                m = analyze_gd(traj, L)
                m.update(landscape=L.key, algo=algo, trial=trial, start=x0.tolist())
                curves.setdefault((L.key, algo), []).append(m.pop("best_curve"))
                all_runs.append(m)

            # --- ACO (fresh seed derived from the same trial seed) ---
            aco = ACO(L, n_ants=40, grid=100, max_steps=ACO_STEPS)
            traj = aco.run(rng=np.random.default_rng(seed + 7))
            m = analyze_aco(traj, L)
            m.update(landscape=L.key, algo="aco", trial=trial, start=None)
            curves.setdefault((L.key, "aco"), []).append(m.pop("best_curve"))
            all_runs.append(m)

            # --- Hybrid ACO->Adam. Same seed as the ACO run above, so the
            # hybrid's ACO phase is identical to standalone ACO and the only
            # difference is the Adam polish that follows -- isolating exactly
            # what the handoff buys. Its trajectory is monotone best-so-far
            # like ACO's, so analyze_aco applies unchanged. ---
            hybrid = HybridACOGD(L, n_ants=40, grid=100, aco_steps=ACO_STEPS)
            traj = hybrid.run(rng=np.random.default_rng(seed + 7))
            m = analyze_aco(traj, L)
            m.update(landscape=L.key, algo="hybrid", trial=trial, start=None)
            curves.setdefault((L.key, "hybrid"), []).append(m.pop("best_curve"))
            all_runs.append(m)
        print(f"  done {N_TRIALS} trials x {len(ALGOS)} algos")

    # ---- save raw runs ----
    with open(os.path.join(DATA, "runs.json"), "w") as f:
        json.dump(all_runs, f, indent=2)

    # ---- aggregate stats ----
    rows = []
    for L in all_landscapes():
        for algo in ALGOS:
            R = [r for r in all_runs if r["landscape"] == L.key and r["algo"] == algo]
            best = np.array([r["best_loss"] for r in R])
            dist = np.array([r["dist_to_min"] for r in R])
            succ = np.array([r["success"] for r in R])
            steps_c = [r["steps_to_converge"] for r in R if r["steps_to_converge"] is not None]
            fev_c = [r["fevals_to_converge"] for r in R if r["fevals_to_converge"] is not None]
            tot_fev = np.array([r["total_fevals"] for r in R])
            ci_lo, ci_hi = wilson_ci(int(succ.sum()), len(R))
            rows.append(dict(
                landscape=L.key,
                algo=algo,
                algo_label=ALGO_LABELS[algo],
                n=len(R),
                success_rate=float(succ.mean()),
                success_ci_lo=float(ci_lo),
                success_ci_hi=float(ci_hi),
                best_loss_mean=float(best.mean()),
                best_loss_std=float(best.std()),
                dist_mean=float(dist.mean()),
                dist_std=float(dist.std()),
                steps_to_converge_mean=(float(np.mean(steps_c)) if steps_c else None),
                fevals_to_converge_mean=(float(np.mean(fev_c)) if fev_c else None),
                total_fevals_mean=float(tot_fev.mean()),
            ))

    with open(os.path.join(DATA, "results_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- mean convergence curves (padded to common length per landscape/algo)
    curve_out = {}
    for (lkey, algo), cs in curves.items():
        m = min(len(c) for c in cs)
        arr = np.array([c[:m] for c in cs])
        curve_out[f"{lkey}__{algo}__mean"] = arr.mean(axis=0)
        curve_out[f"{lkey}__{algo}__std"] = arr.std(axis=0)
    np.savez(os.path.join(DATA, "curves.npz"), **curve_out)

    # ---- human-readable summary ----
    write_summary(rows)
    print("\nWrote results/data/{runs.json, results_table.csv, curves.npz} and results/summary.md")


def write_summary(rows):
    out = os.path.join(os.path.dirname(HERE), "results", "summary.md")
    lines = ["# Results summary\n",
             f"N = {N_TRIALS} trials per (landscape, algorithm). "
             f"GD: {GD_STEPS} steps. ACO: {ACO_STEPS} steps, 40 ants, 100x100 grid. "
             f"Hybrid: ACO ({ACO_STEPS} steps) then Adam polish (200 steps).\n",
             "`success` = best point landed within the per-landscape tolerance of the "
             "true global minimum (i.e. reached the global basin / escaped local minima). "
             "Success shows the point estimate with a 95% Wilson score interval.\n"]
    for lkey in LANDSCAPES:
        lname = LANDSCAPES[lkey]().name
        lines.append(f"\n## {lname}\n")
        lines.append("| Algorithm | Success [95% CI] | Best loss (mean±std) | Dist to min (mean) | Steps→conv | Fevals→conv | Total fevals |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in [x for x in rows if x["landscape"] == lkey]:
            sc = f"{r['steps_to_converge_mean']:.0f}" if r["steps_to_converge_mean"] is not None else "—"
            fc = f"{r['fevals_to_converge_mean']:.0f}" if r["fevals_to_converge_mean"] is not None else "—"
            succ_str = (f"{r['success_rate']*100:.0f}% "
                        f"[{r['success_ci_lo']*100:.0f}–{r['success_ci_hi']*100:.0f}%]")
            lines.append(
                f"| {r['algo_label']} | {succ_str} | "
                f"{r['best_loss_mean']:.3f} ± {r['best_loss_std']:.3f} | "
                f"{r['dist_mean']:.3f} | {sc} | {fc} | {r['total_fevals_mean']:.0f} |"
            )
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
