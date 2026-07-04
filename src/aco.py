"""
Ant Colony Optimization for continuous 2D loss landscapes -- from scratch.

Classical ACO lives on discrete graphs. To apply the *idea* (stigmergy: agents
coordinating indirectly through a shared, decaying pheromone field) to a
continuous landscape, we discretise the search box into a G x G grid of cells.
The colony state is a pheromone matrix `tau[G, G]`. Ants keep continuous
positions but sense and move cell-by-cell.

NO GRADIENTS ARE USED ANYWHERE. An ant only ever *smells* the loss at the
handful of cells in its local neighbourhood (finite sampling, not a derivative)
and the pheromone laid down by the rest of the colony.

Per iteration ("step"), for every ant:
  1. Look at the cells in a local Moore neighbourhood (radius R) around it.
  2. Score each candidate cell by   tau^alpha  *  eta^beta
        - tau : pheromone there  (what the colony has learned is worth visiting)
        - eta : heuristic desirability = high where loss is low (local smell)
     Pick the next cell by roulette-wheel on those scores. With probability
     p_explore the ant instead makes a larger random exploratory jump -- this is
     what lets the swarm hop across ridges that would trap a downhill walker.
  3. Move there (+ sub-cell jitter) and deposit pheromone proportional to how
     good that cell is.
Then, colony-wide:
  4. Evaporate:  tau *= (1 - rho)         (old trails fade)
  5. Diffuse:    small blur of tau        (trails spread to neighbours)

Compute accounting: for program speed we evaluate the loss on the grid once and
cache it, but we still charge one "function evaluation" per ant per cell sensed,
because that sensing is the real work the colony does. This makes the fevals
column an honest apples-to-apples compute comparison against GD (see DECISIONS).
"""

from __future__ import annotations

import numpy as np

from .gd import Trajectory


def _blur(tau):
    """Cheap separable 3-tap [1,2,1]/4 blur -- pheromone diffusion, no scipy."""
    k = np.array([1.0, 2.0, 1.0])
    k = k / k.sum()
    # along rows
    t = (
        np.pad(tau, ((0, 0), (1, 1)), mode="edge")[:, :-2] * k[0]
        + tau * k[1]
        + np.pad(tau, ((0, 0), (1, 1)), mode="edge")[:, 2:] * k[2]
    )
    # along cols
    t = (
        np.pad(t, ((1, 1), (0, 0)), mode="edge")[:-2, :] * k[0]
        + t * k[1]
        + np.pad(t, ((1, 1), (0, 0)), mode="edge")[2:, :] * k[2]
    )
    return t


class ACO:
    def __init__(
        self,
        landscape,
        n_ants=40,
        grid=100,
        max_steps=150,
        alpha=1.0,          # pheromone exponent
        beta=4.0,           # heuristic (loss-smell) exponent
        rho=0.04,           # evaporation rate
        Q=2.0,              # pheromone deposit gain
        tau0=0.1,           # initial pheromone
        eta_gain=6.0,       # how sharply low loss -> high desirability
        sense_radius=2,     # Moore neighbourhood radius for local sensing
        p_explore=0.12,     # chance of a larger random exploratory jump
        explore_radius=8,   # cell radius of an exploratory jump
        diffuse=True,
    ):
        self.L = landscape
        self.n_ants = n_ants
        self.G = grid
        self.max_steps = max_steps
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.Q = Q
        self.tau0 = tau0
        self.eta_gain = eta_gain
        self.R = sense_radius
        self.p_explore = p_explore
        self.explore_radius = explore_radius
        self.diffuse = diffuse

        (xmn, xmx), (ymn, ymx) = landscape.bounds
        self.xmn, self.xmx, self.ymn, self.ymx = xmn, xmx, ymn, ymx
        self.xs = np.linspace(xmn, xmx, self.G)
        self.ys = np.linspace(ymn, ymx, self.G)
        self.dx = (xmx - xmn) / (self.G - 1)
        self.dy = (ymx - ymn) / (self.G - 1)

        # Precompute loss on the grid (used for the heuristic and for viz).
        X, Y = np.meshgrid(self.xs, self.ys)  # shape (G, G): [row=y, col=x]
        self.X, self.Y = X, Y
        self.Zgrid = self.L.value(np.stack([X, Y], axis=-1))
        zmin, zmax = self.Zgrid.min(), self.Zgrid.max()
        znorm = (self.Zgrid - zmin) / (zmax - zmin + 1e-12)
        # desirability: 1 at the lowest loss, exp(-gain) at the highest
        self.eta = np.exp(-self.eta_gain * znorm) + 1e-6

        # neighbourhood offsets (Moore neighbourhood incl. staying put)
        r = self.R
        offs = [(di, dj) for di in range(-r, r + 1) for dj in range(-r, r + 1)]
        self.offsets = np.array(offs)  # (K, 2) as (drow=dy, dcol=dx)

    # --- coordinate helpers --------------------------------------------
    def _to_cell(self, pos):
        """pos (...,2)=(x,y) -> (row=iy, col=ix) integer cells."""
        ix = np.round((pos[..., 0] - self.xmn) / self.dx).astype(int)
        iy = np.round((pos[..., 1] - self.ymn) / self.dy).astype(int)
        ix = np.clip(ix, 0, self.G - 1)
        iy = np.clip(iy, 0, self.G - 1)
        return iy, ix

    def _cell_to_xy(self, iy, ix, rng):
        """Cell centre + sub-cell jitter -> continuous (x,y)."""
        x = self.xmn + ix * self.dx + (rng.random(ix.shape) - 0.5) * self.dx
        y = self.ymn + iy * self.dy + (rng.random(iy.shape) - 0.5) * self.dy
        x = np.clip(x, self.xmn, self.xmx)
        y = np.clip(y, self.ymn, self.ymx)
        return np.stack([x, y], axis=-1)

    def run(self, rng=None, record_full=False, snapshot_every=1):
        if rng is None:
            rng = np.random.default_rng()
        G, n = self.G, self.n_ants
        tau = np.full((G, G), self.tau0, dtype=float)

        # scatter ants across the whole domain
        pos = np.empty((n, 2))
        pos[:, 0] = rng.uniform(self.xmn, self.xmx, n)
        pos[:, 1] = rng.uniform(self.ymn, self.ymx, n)

        traj = Trajectory(algo="aco", landscape=self.L.key)
        traj.meta["n_ants"] = n
        if record_full:
            traj.meta["ants_history"] = []
            traj.meta["phero_history"] = []
            traj.meta["X"] = self.X
            traj.meta["Y"] = self.Y
            traj.meta["Z"] = self.Zgrid
            traj.meta["bounds"] = self.L.bounds

        offsets = self.offsets
        K = len(offsets)
        best_loss = np.inf
        best_pos = pos[0].copy()

        # initial sensing of where the ants landed
        losses0 = self._loss_at(pos)
        traj.fevals += n
        i0 = int(np.argmin(losses0))
        if losses0[i0] < best_loss:
            best_loss = float(losses0[i0])
            best_pos = pos[i0].copy()
        traj.record(best_pos, best_loss)
        if record_full:
            traj.meta["ants_history"].append(pos.copy())
            traj.meta["phero_history"].append(tau.copy())

        for step in range(self.max_steps):
            iy, ix = self._to_cell(pos)  # (n,)
            # candidate cells: (n, K)
            cand_iy = iy[:, None] + offsets[None, :, 0]
            cand_ix = ix[:, None] + offsets[None, :, 1]
            valid = (
                (cand_iy >= 0) & (cand_iy < G) & (cand_ix >= 0) & (cand_ix < G)
            )
            ciy = np.clip(cand_iy, 0, G - 1)
            cix = np.clip(cand_ix, 0, G - 1)

            tau_c = tau[ciy, cix]        # (n, K)
            eta_c = self.eta[ciy, cix]   # (n, K)
            # charge sensing cost: each ant smells every valid candidate cell
            traj.fevals += int(valid.sum())

            score = (tau_c ** self.alpha) * (eta_c ** self.beta)
            score = np.where(valid, score, 0.0)
            ssum = score.sum(axis=1, keepdims=True)
            # ants with all-zero scores (shouldn't happen) fall back to uniform
            probs = np.where(ssum > 0, score / (ssum + 1e-12), valid / valid.sum(axis=1, keepdims=True))

            # roulette-wheel choice per ant (vectorised via cumsum)
            r = rng.random((n, 1))
            cdf = np.cumsum(probs, axis=1)
            choice = (cdf < r).sum(axis=1)
            choice = np.clip(choice, 0, K - 1)

            new_iy = ciy[np.arange(n), choice]
            new_ix = cix[np.arange(n), choice]

            # a fraction of ants instead make a big exploratory jump
            explore = rng.random(n) < self.p_explore
            if explore.any():
                er = self.explore_radius
                jiy = iy[explore] + rng.integers(-er, er + 1, explore.sum())
                jix = ix[explore] + rng.integers(-er, er + 1, explore.sum())
                new_iy[explore] = np.clip(jiy, 0, G - 1)
                new_ix[explore] = np.clip(jix, 0, G - 1)

            pos = self._cell_to_xy(new_iy, new_ix, rng)
            cur_loss = self._loss_at(pos)
            traj.fevals += n

            # deposit: better cells (lower loss / higher eta) get more pheromone
            deposit = self.Q * self.eta[new_iy, new_ix]
            np.add.at(tau, (new_iy, new_ix), deposit)

            # evaporate + diffuse
            tau *= (1.0 - self.rho)
            if self.diffuse:
                tau = _blur(tau)
            np.clip(tau, 1e-6, None, out=tau)

            # track global best across the whole colony
            bi = int(np.argmin(cur_loss))
            if cur_loss[bi] < best_loss:
                best_loss = float(cur_loss[bi])
                best_pos = pos[bi].copy()
            traj.record(best_pos, best_loss)

            if record_full and (step % snapshot_every == 0):
                traj.meta["ants_history"].append(pos.copy())
                traj.meta["phero_history"].append(tau.copy())

        traj.meta["best_pos"] = (float(best_pos[0]), float(best_pos[1]))
        return traj

    def _loss_at(self, pos):
        """Loss at continuous positions, read from the cached grid (nearest)."""
        iy, ix = self._to_cell(pos)
        return self.Zgrid[iy, ix]


ACO_LABEL = "Ant Colony (ACO)"
