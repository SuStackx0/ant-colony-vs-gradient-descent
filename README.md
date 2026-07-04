# Ant Colony vs Gradient Descent: A Visual Race Down a Loss Landscape

A from-scratch comparison of two very different ways to find the minimum of a
2D loss function:

- **Ant Colony Optimization (ACO)** — a gradient-free swarm of "ants" that
  coordinate through a decaying, diffusing **pheromone field** (stigmergy).
- **Gradient Descent** — a single walker using exact gradients, in three
  flavours: **Vanilla**, **Momentum**, and **Adam**.
- **Hybrid (ACO → Adam)** — the punchline: use ACO to find the right basin, then
  hand that point to Adam to polish it to machine precision. It gets **100%
  success *and* ~0 loss on every landscape** — beating both parents.

Both run on the **same four landscapes** (Sphere, Rastrigin, Ackley, Rosenbrock)
so you can watch where gradient descent gets trapped in local minima and where
the ant swarm's exploration escapes them — and at what compute cost.

> **Read `REPORT.md` for the findings.** `DECISIONS.md` documents the design choices.

![Rastrigin race](results/figures/race_rastrigin.gif)

*The race on Rastrigin: the ACO swarm (orange dots + hot pheromone trails) blankets
the multimodal surface and converges on the global basin at ★, while every
gradient-descent walker freezes in whatever local well it started in. Full-size
races for all four landscapes are in `results/figures/race_*.gif`.*

---

## Quick start

Requires **Python 3.9+**. Only three dependencies (numpy, matplotlib, pillow) —
no scipy, no ffmpeg, no web server.

```bash
pip install -r requirements.txt

# reproduce EVERYTHING (sanity checks -> experiments -> figures -> GIFs):
python run_all.py
```

That writes:

- `results/summary.md` and `results/data/results_table.csv` — the stats table
- `results/data/runs.json` — every trial's raw metrics
- `results/figures/landscapes.png` — the four terrains
- `results/figures/convergence.png` — best-loss-vs-progress curves
- `results/figures/summary_bars.png` — success rate & compute comparison
- `results/figures/race_<landscape>.gif` — the animated races (4)
- `results/figures/still_<landscape>.png` — a representative frame of each (4)

Total runtime is ~1 minute (experiments ~6s; the GIFs are the slow part).

## Run pieces individually

```bash
python experiments/smoke_test.py        # gradient checks + "does everything run"
python experiments/run_experiments.py   # N=30 trials x 5 algos x 4 landscapes -> results/
python viz/plots.py                     # static figures
python viz/animate.py                   # the race GIFs + stills
```

## Repository layout

```
.
├── src/                     # core simulation engine
│   ├── landscapes.py        #   4 loss functions + analytical gradients + known minima
│   ├── gd.py                #   Vanilla / Momentum / Adam GD (from scratch) + Trajectory
│   ├── aco.py               #   grid-based Ant Colony Optimization (from scratch)
│   └── hybrid.py            #   ACO -> Adam hybrid (composition of the above two)
├── experiments/
│   ├── smoke_test.py        #   validates gradients, confirms every algo runs
│   └── run_experiments.py   #   experiment harness + statistics
├── viz/
│   ├── style.py             #   shared colorblind-safe (Okabe-Ito) plot style
│   ├── plots.py             #   static figures
│   └── animate.py           #   the racing animations
├── results/
│   ├── summary.md           #   human-readable results table
│   ├── data/                #   runs.json, results_table.csv, curves.npz
│   └── figures/             #   all PNGs + GIFs
├── run_all.py               # one command to reproduce everything
├── REPORT.md                # findings + analysis grounded in the generated data
├── DECISIONS.md             # key design choices and why
├── LICENSE                  # MIT
└── requirements.txt
```

## What each algorithm actually does

- **ACO** (`src/aco.py`): the search box is discretized into a 100×100 grid
  holding a pheromone matrix. 40 ants keep continuous positions but sense loss
  only in a small local neighbourhood and move by a `pheromone^α · desirability^β`
  roulette rule (with occasional large random exploration jumps). Each step:
  deposit pheromone at good cells, **evaporate** all pheromone, **diffuse** it to
  neighbours. **No gradients.**
- **GD** (`src/gd.py`): computes the landscape's exact analytical gradient and
  steps downhill. Momentum adds heavy-ball velocity; Adam adds bias-corrected
  per-coordinate adaptive learning rates. Learning rates are tuned per landscape
  (see `GD_LR`).
- **Hybrid** (`src/hybrid.py`): pure composition — run ACO, read off its best
  point, and seed an Adam run from it. No new search mechanism; it just lets each
  paradigm do the part it's good at (ACO = global basin-finding, Adam = local
  polishing). Compute is charged as ACO fevals + polish fevals, so it competes on
  the same axis as everything else.

Compute is compared in **function evaluations**, not steps, because one ACO step
costs dozens of loss-smells while one GD step costs one gradient eval. See
`DECISIONS.md`.

## Reproducibility

Every run is seeded (`BASE_SEED` in `experiments/run_experiments.py`, per-race
seeds in `viz/animate.py`), so `python run_all.py` reproduces the exact numbers
and figures referenced in `REPORT.md`. Per-landscape seed offsets come from a
landscape's fixed index in the `LANDSCAPES` dict, not from Python's built-in
`hash()` — so results are identical run to run regardless of `PYTHONHASHSEED`
(which is randomized per-process by default and would otherwise silently break
this guarantee).

## Notes

- No external AI/model APIs are used anywhere — this is entirely classical
  numpy/matplotlib code.
- `scipy` is intentionally *not* required; the one thing it'd be used for
  (pheromone diffusion) is a hand-rolled separable blur in `src/aco.py`.

## License

MIT — see [LICENSE](LICENSE).
