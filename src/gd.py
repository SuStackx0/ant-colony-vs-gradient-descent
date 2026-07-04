"""
Gradient-descent optimizers, implemented from scratch.

Three variants, all single-point (one walker rolling downhill):

    - VanillaGD : x <- x - lr * g
    - MomentumGD: v <- mu*v - lr*g ; x <- x + v   (heavy-ball momentum)
    - Adam      : per-parameter adaptive learning rates with bias correction

All three consume the landscape's *analytical* gradient (see landscapes.py for
why analytical rather than finite differences). Each `.run()` returns a
`Trajectory` recording position and loss at every step, plus a function/gradient
evaluation counter so we can compare *compute* against ACO fairly -- one GD step
costs 1 gradient eval + 1 loss eval, whereas one ACO step costs dozens of loss
evals (one per ant per sensed cell). Steps alone are an unfair yardstick; fevals
are the honest one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Trajectory:
    """Full logged history of one optimizer run."""

    algo: str
    landscape: str
    positions: list = field(default_factory=list)  # list of (x, y)
    losses: list = field(default_factory=list)      # list of float (best-so-far view via .best)
    fevals: int = 0                                  # cumulative function/grad evaluations
    meta: dict = field(default_factory=dict)

    def record(self, pos, loss):
        self.positions.append((float(pos[0]), float(pos[1])))
        self.losses.append(float(loss))

    @property
    def positions_arr(self):
        return np.asarray(self.positions)

    @property
    def losses_arr(self):
        return np.asarray(self.losses)

    @property
    def final_loss(self):
        return self.losses[-1] if self.losses else np.inf

    @property
    def best_loss(self):
        return min(self.losses) if self.losses else np.inf

    @property
    def best_pos(self):
        i = int(np.argmin(self.losses_arr))
        return self.positions_arr[i]


class _BaseGD:
    algo = "gd"

    def __init__(self, landscape, lr=0.01, max_steps=300, clip=True):
        self.L = landscape
        self.lr = lr
        self.max_steps = max_steps
        self.clip = clip

    def _init_state(self):
        pass

    def _step(self, x, g):
        raise NotImplementedError

    def run(self, x0, rng=None):
        L = self.L
        x = np.asarray(x0, dtype=float).copy()
        traj = Trajectory(algo=self.algo, landscape=L.key)
        traj.meta["start"] = (float(x[0]), float(x[1]))
        self._init_state()
        # record starting point
        traj.record(x, float(L.value(x)))
        traj.fevals += 1
        for _ in range(self.max_steps):
            g = L.grad(x)
            traj.fevals += 1
            x = self._step(x, g)
            if self.clip:
                x = L.clip(x)
            traj.record(x, float(L.value(x)))
            traj.fevals += 1
        return traj


class VanillaGD(_BaseGD):
    algo = "gd_vanilla"

    def _step(self, x, g):
        return x - self.lr * g


class MomentumGD(_BaseGD):
    algo = "gd_momentum"

    def __init__(self, landscape, lr=0.01, mu=0.9, **kw):
        super().__init__(landscape, lr=lr, **kw)
        self.mu = mu

    def _init_state(self):
        self.v = np.zeros(2)

    def _step(self, x, g):
        self.v = self.mu * self.v - self.lr * g
        return x + self.v


class Adam(_BaseGD):
    algo = "adam"

    def __init__(self, landscape, lr=0.05, beta1=0.9, beta2=0.999, eps=1e-8, **kw):
        super().__init__(landscape, lr=lr, **kw)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

    def _init_state(self):
        self.m = np.zeros(2)
        self.v = np.zeros(2)
        self.t = 0

    def _step(self, x, g):
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * g
        self.v = self.beta2 * self.v + (1 - self.beta2) * (g * g)
        mhat = self.m / (1 - self.beta1 ** self.t)
        vhat = self.v / (1 - self.beta2 ** self.t)
        return x - self.lr * mhat / (np.sqrt(vhat) + self.eps)


# Per-landscape learning rates. Rosenbrock is stiff (b=100) so vanilla/momentum
# need a tiny lr or they explode; Adam is robust enough to keep a larger one.
GD_LR = {
    "sphere":     {"gd_vanilla": 0.10, "gd_momentum": 0.05, "adam": 0.20},
    "rastrigin":  {"gd_vanilla": 0.01, "gd_momentum": 0.008, "adam": 0.10},
    "ackley":     {"gd_vanilla": 0.05, "gd_momentum": 0.03, "adam": 0.15},
    "rosenbrock": {"gd_vanilla": 0.0015, "gd_momentum": 0.0012, "adam": 0.02},
}

GD_ALGOS = ["gd_vanilla", "gd_momentum", "adam"]

GD_LABELS = {
    "gd_vanilla": "Vanilla GD",
    "gd_momentum": "Momentum GD",
    "adam": "Adam",
}


def make_gd(algo, landscape, max_steps=300):
    lr = GD_LR[landscape.key][algo]
    if algo == "gd_vanilla":
        return VanillaGD(landscape, lr=lr, max_steps=max_steps)
    if algo == "gd_momentum":
        return MomentumGD(landscape, lr=lr, max_steps=max_steps)
    if algo == "adam":
        return Adam(landscape, lr=lr, max_steps=max_steps)
    raise ValueError(algo)
