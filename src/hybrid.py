"""
Hybrid ACO -> GD: the "obvious engineering move" REPORT.md names but never
builds (see Finding 3 / the bottom line).

The two paradigms fail in exactly opposite ways on multimodal terrain:
  - ACO (src/aco.py) reliably finds the right *basin* (100% success on
    Rastrigin/Ackley) but its achievable loss is floored by the pheromone
    grid's cell resolution -- it can never land closer than ~half a cell to
    the true minimum.
  - GD (src/gd.py), once it's in the right basin, polishes to machine
    precision -- but a single downhill walker can't see past the nearest
    ridge to find that basin in the first place.

HybridACOGD does nothing clever: run the full ACO colony exactly as before,
read off its best point (`traj.meta["best_pos"]`), and hand that point to an
Adam optimizer as its starting position. No new search mechanism -- this is
pure composition of the two existing classes.

Why Adam for the polish step (and not Momentum, which wins most of the GD
head-to-heads in REPORT.md Finding 4/5)? Once ACO has already localized the
search to a small neighbourhood of the true minimum, the remaining terrain is
no longer "escape a basin", it's "polish inside one" -- and on Ackley in
particular that neighbourhood is itself riddled with a fine ripple (the
cos(2*pi*x) term has period 1, so there are shallow secondary wells within a
fraction of a unit of the global minimum). In testing, Momentum's fixed
velocity got trapped in the first such ripple it met; Adam's per-coordinate
step normalization walks through them. See `POLISH_LR` below for the (much
smaller than GD_LR's) learning rates this needs -- the hybrid starts an order
of magnitude closer to the optimum than a cold GD start ever does, so a much
gentler step size both converges and doesn't overshoot back out of the basin.

Compute accounting: `traj.fevals` on the returned trajectory is
ACO_fevals + polish_fevals -- exactly the two real phases of work, nothing
more -- so the hybrid competes on the same fevals axis as every other
algorithm in this study (see DECISIONS.md).
"""

from __future__ import annotations

import numpy as np

from .aco import ACO
from .gd import Adam, Trajectory

# Learning rates for the *polish* phase only. These are deliberately much
# smaller than GD_LR (src/gd.py) because GD_LR is tuned for a cold start
# anywhere in the box, whereas the polish phase starts already within
# roughly half a pheromone cell of the true minimum -- a large step here
# would just overshoot back out of the basin ACO just found.
POLISH_LR = {
    "sphere": 0.05,
    "rastrigin": 0.01,
    "ackley": 0.002,
    "rosenbrock": 0.005,
}

HYBRID_LABEL = "Hybrid (ACO -> Adam)"


class HybridACOGD:
    """Phase 1: full ACO search. Phase 2: seed Adam from ACO's best point."""

    algo = "hybrid"

    def __init__(
        self,
        landscape,
        n_ants=40,
        grid=100,
        aco_steps=150,
        polish_steps=200,
        polish_lr=None,
    ):
        self.L = landscape
        self.aco = ACO(landscape, n_ants=n_ants, grid=grid, max_steps=aco_steps)
        self.polish_steps = polish_steps
        self.polish_lr = polish_lr if polish_lr is not None else POLISH_LR[landscape.key]

    def run(self, rng=None, record_full=False, snapshot_every=1):
        if rng is None:
            rng = np.random.default_rng()

        # --- phase 1: ACO locates the basin (unchanged from src/aco.py) ---
        aco_traj = self.aco.run(rng=rng, record_full=record_full, snapshot_every=snapshot_every)
        handoff_pos = np.array(aco_traj.meta["best_pos"], dtype=float)

        # --- phase 2: Adam polishes from the handoff point ---
        polisher = Adam(self.L, lr=self.polish_lr, max_steps=self.polish_steps)
        gd_traj = polisher.run(handoff_pos)

        # --- stitch into one Trajectory so downstream code (experiment
        # harness, convergence plots, animations) treats "hybrid" exactly
        # like any other single algorithm ---
        traj = Trajectory(algo=self.algo, landscape=self.L.key)
        traj.meta["handoff_step"] = len(aco_traj.losses)  # index where phase 2 begins
        traj.meta["handoff_pos"] = aco_traj.meta["best_pos"]
        traj.meta["handoff_loss"] = aco_traj.best_loss
        traj.meta["aco_fevals"] = aco_traj.fevals
        traj.meta["gd_fevals"] = gd_traj.fevals
        traj.meta["aco_steps"] = len(aco_traj.losses)
        traj.meta["gd_steps"] = len(gd_traj.losses)

        # ACO phase: its positions/losses are already a running best-so-far.
        traj.positions.extend(aco_traj.positions)
        traj.losses.extend(aco_traj.losses)
        # GD phase: keep recording a running best so the stitched curve stays
        # monotone (a rare uphill polish step shouldn't un-floor the best).
        run_best = aco_traj.best_loss
        for pos, loss in zip(gd_traj.positions, gd_traj.losses):
            run_best = min(run_best, loss)
            traj.positions.append(pos)
            traj.losses.append(run_best)

        traj.fevals = aco_traj.fevals + gd_traj.fevals
        best_i = int(np.argmin(traj.losses))
        traj.meta["best_pos"] = traj.positions[best_i]

        if record_full:
            # reuse ACO's swarm/pheromone history for animation; the polish
            # phase is a single point so it's carried separately.
            for key in ("ants_history", "phero_history", "X", "Y", "Z", "bounds"):
                traj.meta[key] = aco_traj.meta[key]
            traj.meta["polish_positions"] = gd_traj.positions_arr

        return traj
