# DONE — build summary

Everything in the brief is built, run, and verified. `python run_all.py`
reproduces the whole thing end-to-end (exit 0), and results are now fully
deterministic (fixed seeds; `PYTHONHASHSEED` no longer affects output).

## What to look at first (when you're back)

1. **`results/figures/race_rastrigin.gif`** — the money shot (also embedded at the
   top of the README). Gradient-descent walkers freeze in local wells while the
   ant swarm + pheromone field converge on the true minimum.
2. **`results/figures/convergence.png`** — watch the **black Hybrid line**: on
   Rastrigin/Ackley it rides ACO's floor, then falls off a cliff to ~1e-7 at the
   ACO→Adam handoff. That's the study's thesis in one picture.
3. **`REPORT.md`** — the findings, grounded in the actual generated numbers.
   Start at §3. The payoff is **Finding 6 (the ACO→Adam hybrid)**; the deepest
   idea is the *coarse-global vs fine-local* split (Findings 1–3).
4. **`results/figures/summary_bars.png`** — all five algorithms, success vs cost.
5. The other three races: `race_ackley.gif`, `race_rosenbrock.gif`, `race_sphere.gif`.

## The headline result

| Landscape | ACO | Best plain GD | **Hybrid (ACO→Adam)** | Takeaway |
|---|---|---|---|---|
| Sphere (convex) | 100% | 100% | **100%** | GD alone wins here — **~2,300× cheaper** than ACO |
| Rastrigin (multimodal) | 100% | 7% | **100%** | plain GD can't escape; hybrid escapes *and* hits 0 loss |
| Ackley (plateau+funnel) | 100% | 20% (mom.) | **100%** | GD stalls on the flat plateau; hybrid sweeps in and polishes |
| Rosenbrock (curved valley) | 100% | 100% (mom.) | **100%** | conditioning test — momentum, not paradigm, matters |

The story in one line: ACO always finds the right *basin* but floors out at grid
precision; GD polishes to machine precision but only from the right basin; the
**hybrid composes them and is the only method that is 100% reliable AND ~0 loss on
every landscape**, for essentially the cost of ACO alone.

## Definition-of-done checklist (all ✅)

1. ✅ 5 algorithms (ACO, Vanilla/Momentum GD, Adam, **Hybrid**) run on all 4
   landscapes with logged trajectory data (`src/`, verified by `smoke_test.py`).
2. ✅ Harness ran **N=30 trials × 5 algos × 4 landscapes = 600 runs**
   (`results/data/runs.json`); table in `results/summary.md` +
   `results/data/results_table.csv`, now with 95% Wilson confidence intervals.
3. ✅ Working visualizations: 4 animated race GIFs + 4 stills + 3 analysis charts
   (`results/figures/`); the race GIF is embedded in the README.
4. ✅ `REPORT.md` with real, data-grounded findings (six of them).
5. ✅ `README.md` verified: `python run_all.py` reproduces every output.
6. ✅ `DECISIONS.md` documents the key autonomous choices.
7. ✅ No broken code — full pipeline runs clean (gradients validated to <1e-3 rel.
   error; two consecutive runs produce identical `results/summary.md`).

## Where things live

```
src/          landscapes.py · gd.py · aco.py · hybrid.py   (core engine, from scratch)
experiments/  smoke_test.py · run_experiments.py
viz/          style.py · plots.py · animate.py
results/      summary.md · data/{runs.json,results_table.csv,curves.npz} · figures/*
run_all.py    one-command reproduce
REPORT.md · README.md · DECISIONS.md · LICENSE · requirements.txt
```

## Notes / caveats (honest)

- The ACO→GD hybrid the report hypothesized is now **built and measured**
  (`src/hybrid.py`, Finding 6) — it closes ACO's grid-precision floor (Rastrigin
  1.052 → 0.000, Ackley 0.333 → 0.000).
- ACO's standalone loss floor is the 100×100 pheromone-grid resolution, not a bug
  (Finding 3). Compute is compared in **function evaluations**, not steps (one ACO
  step ≈ dozens of loss evals). See `DECISIONS.md`.
- Results are deterministic: per-landscape seeds come from a fixed index in the
  `LANDSCAPES` dict, not Python's per-process-salted `hash()`.
- No git commit was made, per your instruction — everything is in the working tree
  for review. A `.gitignore` is included for when you do commit.
- No external AI/model APIs anywhere; pure numpy/matplotlib.
