# DECISIONS.md

Key autonomous choices made while building this project, with reasoning. (Built
end-to-end with no user input available, so every fork was decided here.)

## Scope & stack

- **Language / libraries: numpy + matplotlib + Pillow only.** No scipy, no
  plotly, no ffmpeg, no web frontend build tooling. `scipy` was *not* installed
  in the environment, so rather than add an install dependency I hand-rolled the
  one thing I'd have used it for (Gaussian-ish pheromone diffusion → a separable
  3-tap `[1,2,1]/4` blur in `src/aco.py::_blur`). Fewer moving parts = the
  "one command actually works" requirement is easier to guarantee.
- **Visualization = matplotlib animation → GIF (Pillow writer).** I chose this
  over a web/Plotly/D3 frontend because it runs fully headless and
  deterministically from a single Python process, which is what "execute
  autonomously and reliably" demands. GIFs are viewable with zero tooling. MP4
  was ruled out because `ffmpeg` isn't available.

## Landscapes

- **Four, not three:** Sphere (convex control), Rastrigin (regular local-minima
  egg-carton), Ackley (flat plateau + central funnel), Rosenbrock (narrow curved
  ill-conditioned valley). The extra one (Sphere) is the control that proves the
  optimizers work at all and exposes ACO's precision floor.
- **Standard textbook parameterizations** (Rastrigin A=10, Ackley a=20/b=0.2/
  c=2π, Rosenbrock a=1/b=100) and standard search boxes, so results are
  comparable to the literature. Each has a known global minimum used for scoring.

## Gradients: analytical, not finite-difference

- GD uses **analytical gradients** (closed forms in `src/landscapes.py`). All
  four functions have clean derivatives, so analytical is exact and cheap — no
  reason to eat finite-difference noise/cost. To keep myself honest I also
  implemented `grad_numeric` (central differences) and a unit check
  (`experiments/smoke_test.py`) asserting the analytical gradient matches it to
  <1e-3 relative error on 200 random points per landscape. All pass.
- **ACO never uses a gradient** — only `value()`. That's the whole point.

## ACO design (the interesting part)

Classical ACO is for discrete graphs; applying it to a continuous landscape
required choices:

- **Grid-discretized pheromone field (100×100).** The colony state is a
  `tau[G,G]` matrix. Ants keep continuous positions but sense/move cell-by-cell.
  This is the honest way to get real pheromone deposit/decay/**diffusion**
  mechanics rather than faking it.
- **Movement rule:** each ant scores the cells in a local Moore neighbourhood
  (radius 2) by `tau^α · η^β`, where `η` (heuristic desirability) is high where
  loss is low, and picks by roulette wheel. `α=1, β=4` (heuristic-heavy — the
  colony is strongly loss-seeking but pheromone still shapes where effort pools).
- **Exploration jumps:** 12% of ant-moves per step are a larger random jump
  (radius 8 cells) instead of a local step. This is what lets individual ants
  hop across ridges between basins — without it the swarm would settle as
  locally as GD.
- **Evaporation ρ=0.04 + diffusion (blur) every step.** Old trails fade;
  deposits spread to neighbours. Deposit ∝ desirability of the landed cell.
- **40 ants, 150 steps.** Enough swarm to cover the box from scattered starts;
  the reported ACO result is the single best point any ant ever found (a colony
  returns its best, and scattered starts = built-in multi-start, which is a
  genuine and fair swarm advantage over single-start GD).

### Compute accounting (important for fairness)

For program speed the loss is evaluated on the grid once and cached, but the
harness still **charges one function evaluation per ant per cell sensed**,
because that sensing is the real work a colony does. So the `total_fevals` /
`fevals_to_converge` columns are an honest apples-to-apples compute comparison:
one GD step = ~1 gradient eval; one ACO step = dozens of loss evals. Steps alone
would flatter ACO enormously, so the report leans on **fevals**, not steps.

## GD hyperparameters

- **Per-landscape learning rates** (`src/gd.py::GD_LR`). Rosenbrock's b=100
  makes it stiff, so vanilla/momentum need a tiny lr (≈1e-3) or they diverge;
  Adam tolerates a larger one. Using one global lr would have made the
  comparison about "did I pick a lr that blows up" rather than about the
  algorithms. Momentum μ=0.9; Adam β1=0.9, β2=0.999, ε=1e-8 (textbook).
- **GD gets 400 steps, ACO 150.** Generous budgets for both; neither is
  bottlenecked by step count on convergence (the curves plateau well before the
  end), so the comparison reflects capability, not truncation.

## Experiment protocol

- **N=30 trials** per (landscape, algorithm) — enough for stable success-rate
  and mean/std without long runtimes (~6s total).
- **Fairness:** within a trial all algorithms share one base seed; the three GD
  variants share the *same random start point* (so we compare optimizers, not
  luck of the draw); ACO scatters its swarm from the same seed.
- **"Success" = distance-to-true-global-min < per-landscape tolerance**
  (0.3–0.5). I used a *distance* threshold, not a loss threshold, because ACO's
  grid discretization floors its achievable loss (it can't get closer than the
  nearest cell). Distance-to-basin is the fair "did it find the right place?"
  metric for both; final loss is reported separately.

## The ACO→GD hybrid (added after the first analysis)

Once the data showed the clean *coarse-global vs fine-local* split (ACO finds the
basin but floors at grid precision; GD is precise but gets trapped), the obvious
move was to compose them, so I did (`src/hybrid.py`):

- **Pure composition, no new search mechanism:** run the existing ACO unchanged,
  read its best point (`traj.meta["best_pos"]`), and use it as the start point for
  an `Adam` run. That's it. The point is to show the *combination* wins, not to
  invent a third algorithm.
- **Adam, not Momentum, for the polish** — even though Momentum wins most plain-GD
  head-to-heads. After ACO localises the search, the remaining job is "polish
  inside a basin", and Ackley's cos-ripple has shallow wells within a fraction of
  a unit of the optimum; Momentum's velocity overshoots into the first one while
  Adam's per-coordinate normalisation steps through. `POLISH_LR` is also an order
  of magnitude smaller than `GD_LR` because the polish starts ~half a cell from
  the optimum — a cold-start step size would overshoot back out.
- **Honest compute:** the hybrid's `fevals` = ACO fevals + polish fevals; it
  competes on the same axis as everything else. It reaches the basin in its ACO
  phase (seeded identically to standalone ACO), so basin-reaching cost = ACO's and
  the polish adds only ~400 fevals.
- **Fair seeding:** the hybrid's ACO phase uses the *same* seed as the standalone
  ACO run in each trial, so the only difference between the two is the polish —
  isolating exactly what the handoff buys.

## Reproducibility fix (deterministic seeds)

The per-trial seed originally mixed in `hash(L.key)`, but Python salts string
hashing per process (`PYTHONHASHSEED`), so "reproducible" runs were silently
non-reproducible — a fresh run didn't match the quoted numbers. Fixed to use the
landscape's fixed index in the ordered `LANDSCAPES` dict
(`list(LANDSCAPES).index(L.key) * 101`). Two consecutive `run_all.py` runs now
produce byte-identical `results/summary.md`.

## Statistics: Wilson confidence intervals

Success rates are proportions from N=30, so bare percentages overstate certainty.
`run_experiments.py` reports a 95% **Wilson score interval** for each (a few lines
of numpy, no scipy) — chosen over the normal approximation because it stays inside
[0,1] at the 0%/100% extremes, which is exactly where our headline numbers sit.

## Things I deliberately did NOT do

- No external AI/model APIs of any kind (per instructions) — everything is
  classical numpy math.
- No production hardening (config files, CLI arg parsing, packaging). This is a
  study/exploration repo; over-engineering was explicitly discouraged.
- Didn't chase ACO to machine-precision minima — its value is *global search*,
  and its precision floor is itself one of the findings (see REPORT.md).
