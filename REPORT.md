# Ant Colony vs Gradient Descent: A Visual Race Down a Loss Landscape

*A study comparing a gradient-free stigmergic swarm (Ant Colony Optimization)
against three gradient-based optimizers (Vanilla GD, Momentum GD, Adam) — and an
ACO→Adam hybrid that beats them all — on four 2D loss landscapes.*

All numbers below come from the actual run in this repo:
`results/summary.md`, `results/data/results_table.csv` — **N = 30 trials** per
(landscape, algorithm), GD = 400 steps, ACO = 40 ants × 150 steps on a 100×100
pheromone grid.

---

## 1. What was built, and why

Two philosophies of search, on identical terrain:

- **Ant Colony Optimization (ACO)** — 40 simple agents scattered across the box.
  Each ant only *smells* the loss in a small local neighbourhood and follows a
  shared **pheromone field** that it and its nest-mates deposit, that **decays**
  (evaporation) and **spreads** (diffusion) every step. No gradient is ever
  computed. Search is emergent: good regions accumulate pheromone, pheromone
  attracts ants, ants deposit more. Occasional large random jumps let individuals
  hop between basins. The colony "returns" the best point any ant ever found.
- **Gradient descent** — a single walker that computes the *exact analytical
  gradient* and steps downhill. Three flavours: **Vanilla** (plain step),
  **Momentum** (heavy-ball velocity), **Adam** (per-coordinate adaptive steps).
- **Hybrid (ACO→Adam)** — pure composition of the two above: ACO finds the basin,
  then Adam polishes from ACO's best point. Added after seeing Findings 1–3; it is
  the study's punchline (Finding 6).

The four landscapes were chosen to isolate different failure modes (see them in
`results/figures/landscapes.png`):

![landscapes](results/figures/landscapes.png)

| Landscape | Character | What it tests |
|---|---|---|
| **Sphere** | single convex bowl | control — can the method optimize at all, and how cheaply? |
| **Rastrigin** | regular grid of ~100 local minima | can it escape local minima? |
| **Ackley** | near-flat outer plateau + sharp central funnel | can it search where the gradient is ≈ 0? |
| **Rosenbrock** | one long, curved, ill-conditioned valley | *not* a local-minima trap — a **conditioning** test |

Gradients are analytical (verified against central differences to <1e-3 rel.
error). Compute is measured in **function evaluations (fevals)**, not steps,
because one ACO step does dozens of loss-smells while one GD step does one
gradient eval — steps alone would wildly flatter ACO. See `DECISIONS.md`.

---

## 2. Results

Full table in `results/summary.md`. Headline metrics:

**Success rate = fraction of 30 trials whose best point reached the global basin
(escaped the local minima).**

| Landscape | ACO | Vanilla GD | Momentum GD | Adam | Hybrid (ACO→Adam) |
|---|---|---|---|---|---|
| Sphere | 100% | 100% | 100% | 100% | **100%** |
| Rastrigin | 100% | 0% | 7% | 0% | **100%** |
| Ackley | 100% | 3% | 20% | 3% | **100%** |
| Rosenbrock | 100% | 47% | 100% | 37% | **100%** |

(95% Wilson intervals are in `results/summary.md`; e.g. the 100%s are [89–100%] at
N=30 and the 0%s are [0–11%].)

**Best loss found (mean ± std):**

| Landscape | ACO | Vanilla GD | Momentum GD | Adam | Hybrid (ACO→Adam) |
|---|---|---|---|---|---|
| Sphere | 0.005 ± 0.000 | 0.000 | 0.000 | 0.000 | **0.000** |
| Rastrigin | 1.052 ± 0.000 | 16.8 ± 11.1 | 13.6 ± 11.3 | 15.9 ± 11.8 | **0.000** |
| Ackley | 0.333 ± 0.000 | 8.00 ± 2.94 | 6.05 ± 4.08 | 7.78 ± 3.00 | **0.000** |
| Rosenbrock | 0.001 ± 0.003 | 0.535 ± 0.901 | 0.004 ± 0.005 | 1.197 ± 1.894 | **0.000** |

The Hybrid column is the headline: it is the only method that is **both** 100%
reliable *and* precise on every landscape — it inherits ACO's basin-finding and
Adam's polishing (see Finding 6).

**Compute to reach the global basin (mean fevals; "—" = never got there):**

| Landscape | ACO | Vanilla GD | Momentum GD | Adam | Hybrid³ |
|---|---|---|---|---|---|
| Sphere | 22,574 | 23 | **10** | 50 | ≈22,600 |
| Rastrigin | 33,276 | — | 14¹ | — | ≈33,300 |
| Ackley | 7,618 | 2² | **28** | 2² | ≈7,600 |
| Rosenbrock | 25,369 | 61 | 168 | 219 | ≈25,400 |

¹ Momentum "converged" on Rastrigin in only 2 of 30 trials — the 14 fevals is
the average of those two lucky starts, not a capability.
² Vanilla's and Adam's Ackley "convergence" is a single lucky trial each
(1 of 30) whose random start happened to already land inside the tolerance
ball — 2 fevals reflects that fluke, not a real escape.
³ The Hybrid reaches the global basin *during its ACO phase* (its ACO phase is
seeded identically to the standalone ACO run), so its basin-reaching cost equals
ACO's. The Adam polish that follows adds only ~400 more fevals but drives the
loss from ACO's grid floor down to ~0 — i.e. the precision in the Best-loss table
above is essentially free on top of the basin-finding cost. Total run fevals
(ACO + polish) are in `results/summary.md`.

![summary bars](results/figures/summary_bars.png)
![convergence](results/figures/convergence.png)

---

## 3. Specific findings (grounded in this data)

### Finding 1 — On multimodal terrain, ACO wins decisively on *reliability*, and GD essentially can't compete.

On **Rastrigin, ACO reached the global basin in 100% of runs; the best GD variant
managed 7%** (and that was two lucky starts out of 30). On **Ackley, ACO hit
100% vs GD's best of 20%.** The mechanism is visible in
`results/figures/still_rastrigin.png`: every GD walker is frozen inside whatever
local well it started in (you can see Vanilla and Adam oscillating in a
bottom-right well, Momentum stranded in another), while the pheromone field has
lit up the central global basin and the ant swarm has pooled there. GD's fatal
flaw on Rastrigin is that the local gradient always points into the *nearest*
well — the derivative literally cannot see past the ridge to the next one. ACO
never asks for a derivative; it samples finite neighbourhoods and, crucially,
runs 40 scattered searchers with random basin-hopping jumps, so *someone* lands
in the good basin and pheromone reinforcement concentrates the colony there.

![rastrigin still](results/figures/still_rastrigin.png)

### Finding 2 — ...but ACO pays for it with 100–1000× more compute, and that gap is widest exactly where GD is fine.

On the convex **Sphere, Momentum GD reaches the basin in ~10 fevals; ACO needs
~22,600** — a **~2,300× compute penalty** to accomplish something trivial. ACO's
total-run cost is ~150k fevals on *every* landscape (it always runs its full
swarm×steps budget) versus ~800 for GD. So the honest summary is a
**reliability-for-compute trade**: ACO buys robustness to local minima at a
price of two-to-three orders of magnitude more loss evaluations. If you *know*
your problem is convex, using ACO is enormously wasteful; the swarm's whole value
is insurance against traps that may not exist.

### Finding 3 — ACO finds the right *basin* but not the exact *point*; GD, when it succeeds, polishes to machine precision.

ACO's best loss floors out at **0.005 (Sphere), 0.333 (Ackley), 1.052
(Rastrigin)** — and the std on those is ~0.000, i.e. it hits the *same* floor
every time. That floor is the pheromone grid's resolution: with a 100×100 grid,
the nearest cell to the true minimum is ~0.05 away, and on Rastrigin/Ackley that
small offset costs ~1.0 / ~0.33 in loss. GD has no such floor — on the Sphere all
three variants drive the loss to numerical zero (1e-18 to 1e-77 depending on the
variant, reported as 0.000). This is the
complementary weakness to Finding 1: **ACO is a coarse global locator, GD is a
fine local polisher.** The obvious engineering move — ACO to find the basin, then
a few GD steps to polish — would get the best of both, and the data makes the
case for it directly.

### Finding 4 — Among the GD variants, momentum is the best escape artist; Adam is surprisingly bad at it.

Momentum GD is the only gradient method that reliably escapes anything: **20% on
Ackley, 100% on Rosenbrock**, vs Vanilla's **3% / 47%** and Adam's **3% / 37%**.
Two different mechanisms, same cause — accumulated velocity:
- On **Ackley's flat plateau the gradient is nearly zero**, so Vanilla and Adam
  almost never reach the funnel — each succeeds in just 1 of 30 trials, a lucky
  start already inside the tolerance ball rather than a real escape (see the
  compute-table footnote). Momentum accumulates those tiny consistent pushes
  into enough velocity to coast across the plateau and drop in (20%).
- Adam actively *hurts* here too: it normalizes each step by the gradient's
  recent magnitude, so on the plateau it *amplifies* near-zero gradients into
  noisy unit-ish steps that wander rather than build directional momentum — its
  one success is a start-point fluke, and it never out-escapes momentum despite
  "adaptive" being its selling point.

### Finding 5 — Rosenbrock isn't about escaping traps at all; it's about conditioning, and there momentum shines while Adam stumbles.

Rosenbrock is unimodal — there are no local minima to escape — so the 53%/63%
"failures" of Vanilla/Adam are *not* getting stuck, they're **failing to crawl
the length of the curved valley within the step budget**. The valley floor
descends toward (1,1) only very gently while the walls are steep (the b=100
conditioning), so Vanilla oscillates across the walls and inches forward; Adam's
per-coordinate step normalization makes it cautious along the low-curvature
valley direction and it runs out of steps (best loss 1.2). **Momentum is
tailor-made for this**: velocity accumulates along the consistent down-valley
direction and averages out the cross-valley oscillation, so it completes the
crawl every time (100%, best loss 0.004) — see the green trail in
`results/figures/still_rosenbrock.png` already most of the way up the valley
while blue/pink lag. ACO also nails it (100%) but for a different reason: the
pheromone field simply tiles the entire valley floor and an ant finds the end.

![rosenbrock still](results/figures/still_rosenbrock.png)

### Finding 6 — The ACO→Adam hybrid beats both parents: it is the only method that is 100% reliable *and* precise everywhere.

Findings 1–3 set up a clean trade: ACO always finds the right *basin* but floors
out at grid precision (1.052 on Rastrigin, 0.333 on Ackley); GD polishes to
machine precision but only from the right basin, which it usually can't reach on
multimodal terrain. So I built the obvious composition — run ACO, take its best
point, hand it to Adam — and measured it. **The hybrid gets 100% success and
~0.000 best loss on all four landscapes** (success table + best-loss table
above). On Rastrigin it turns ACO's 1.052 floor into `0.000`; on Ackley it turns
0.333 into `0.000`; and it keeps ACO's 100% basin-success that plain GD never had.

The convergence plot makes the mechanism literal — the black hybrid curve is the
clearest thing in the figure:

![convergence](results/figures/convergence.png)

On Rastrigin and Ackley the black line **rides exactly on top of ACO's orange
floor** until ~0.43 of the run, then falls off a cliff straight down to ~1e-7.
That cliff is the handoff: the ACO phase is 150 steps and the Adam polish is 200,
so the switch happens at 151/352 ≈ 0.43. Everything left of the cliff is ACO
finding the basin; everything right of it is Adam polishing inside that basin to a
precision ACO structurally cannot reach. Crucially (Finding 3's footnote), the
polish costs only ~400 extra fevals on top of ACO's ~20–33k — the precision is
nearly free once the basin is found. This is the whole study's thesis made
executable: **the two paradigms fail in opposite ways, so composing them cancels
both failure modes.**

*(Implementation note: the polish step uses Adam rather than the otherwise-better
Momentum. Once ACO has localised the search, Ackley's fine cos-ripple has shallow
wells within a fraction of a unit of the optimum; Momentum's accumulated velocity
overshoots into the first one, while Adam's per-coordinate normalisation steps
through them. See `src/hybrid.py`.)*

---

## 4. The races (animations)

Each GIF advances every algorithm by the same *fraction of its run* so they start
and finish together — watch who reaches the ★ and who gets stranded. A live
readout shows each algorithm's best loss.

| Landscape | Animation | One-line takeaway |
|---|---|---|
| Sphere | `results/figures/race_sphere.gif` | GD dives straight to the bottom in a few steps; ants slowly swarm in. GD's easy win. |
| Rastrigin | `results/figures/race_rastrigin.gif` | GD walkers freeze in local wells; the pheromone field and swarm converge on the center. ACO's signature win. |
| Ackley | `results/figures/race_ackley.gif` | GD stalls out on the flat plateau; the swarm sweeps inward to the funnel. |
| Rosenbrock | `results/figures/race_rosenbrock.gif` | Momentum GD and the swarm both crawl the banana valley; Vanilla/Adam lag. |

---

## 5. Bottom line

There is no universal winner — the landscapes were chosen to make that concrete:

- **Convex / well-conditioned (Sphere):** gradient descent, hands down —
  hundreds-to-thousands of times cheaper and exact to machine precision. The
  swarm is pure overhead here.
- **Rugged / multimodal (Rastrigin, Ackley):** ACO, decisively — 100% vs
  0–20%. A single downhill walker cannot see past the nearest ridge; a scattered,
  pheromone-coordinated swarm with random jumps routinely does.
- **Ill-conditioned but unimodal (Rosenbrock):** momentum matters more than the
  paradigm — Momentum GD *and* ACO solve it 100%, Vanilla/Adam don't.

The deepest single lesson from the data is the **coarse-global vs fine-local
split** (Findings 1–3): ACO's exploration finds the right *basin* almost anywhere
but can't pin the exact point, while GD pins the point precisely but only if it
starts in the right basin. They fail in exactly opposite ways — which is exactly
why the **ACO→Adam hybrid (Finding 6) dominates the whole table**: it is the only
method that is simultaneously 100% reliable and machine-precise on every
landscape, because it lets each paradigm do only the half it is good at, for
essentially the cost of ACO alone. The comparison isn't just "A vs B" — it
diagnoses two opposite failure modes and then engineers them away.
