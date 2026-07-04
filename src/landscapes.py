"""
Loss landscapes for the ACO-vs-GD race.

Each landscape is a real 2D mathematical function f(x, y) with a *known* global
minimum, so we can objectively score how close every optimizer got. Every
landscape exposes:

    - value(P)      : loss at point(s) P, shape (...,2) -> (...)
    - grad(P)       : analytical gradient at point(s), shape (...,2) -> (...,2)
    - grad_numeric  : central-difference gradient (used to sanity-check `grad`)
    - bounds        : ((xmin, xmax), (ymin, ymax)) search box
    - global_min    : (x*, y*) location of the global minimum
    - global_min_val: f(x*, y*)
    - name / key    : human / machine names

Design choice: gradient descent uses the *analytical* gradients below. All four
functions have clean closed-form derivatives, so analytical gradients are exact
and cheap -- there is no reason to eat the noise/cost of finite differences for
GD. (We still ship `grad_numeric` and a unit check so the analytical formulas
are verifiably correct.) ACO, by contrast, never touches any gradient -- it only
ever calls `value()`. See DECISIONS.md.
"""

from __future__ import annotations

import numpy as np


class Landscape:
    """Base class. Subclasses implement `value` and `grad`."""

    name = "landscape"
    key = "landscape"
    bounds = ((-5.0, 5.0), (-5.0, 5.0))
    global_min = (0.0, 0.0)
    global_min_val = 0.0

    def value(self, P):
        raise NotImplementedError

    def grad(self, P):
        raise NotImplementedError

    # --- shared helpers -------------------------------------------------
    def grad_numeric(self, P, eps=1e-5):
        """Central-difference gradient. Used only to validate `grad`."""
        P = np.asarray(P, dtype=float)
        g = np.zeros_like(P)
        for d in range(P.shape[-1]):
            step = np.zeros(P.shape[-1])
            step[d] = eps
            g[..., d] = (self.value(P + step) - self.value(P - step)) / (2 * eps)
        return g

    def clip(self, P):
        """Keep points inside the search box."""
        P = np.asarray(P, dtype=float).copy()
        (xmn, xmx), (ymn, ymx) = self.bounds
        P[..., 0] = np.clip(P[..., 0], xmn, xmx)
        P[..., 1] = np.clip(P[..., 1], ymn, ymx)
        return P

    def grid(self, n=200):
        """Return X, Y, Z meshes for contour/surface plotting."""
        (xmn, xmx), (ymn, ymx) = self.bounds
        xs = np.linspace(xmn, xmx, n)
        ys = np.linspace(ymn, ymx, n)
        X, Y = np.meshgrid(xs, ys)
        P = np.stack([X, Y], axis=-1)
        Z = self.value(P)
        return X, Y, Z


class Sphere(Landscape):
    """Convex paraboloid (a.k.a. the sphere function). The easy control case:
    a single bowl, no local minima. Everything should nail this."""

    name = "Sphere (convex bowl)"
    key = "sphere"
    bounds = ((-5.0, 5.0), (-5.0, 5.0))
    global_min = (0.0, 0.0)
    global_min_val = 0.0

    def value(self, P):
        P = np.asarray(P, dtype=float)
        return P[..., 0] ** 2 + P[..., 1] ** 2

    def grad(self, P):
        P = np.asarray(P, dtype=float)
        return 2.0 * P


class Rastrigin(Landscape):
    """Rastrigin: a convex-ish global trend covered in a regular egg-carton of
    local minima. The canonical "does your optimizer get stuck?" test."""

    name = "Rastrigin (many local minima)"
    key = "rastrigin"
    bounds = ((-5.12, 5.12), (-5.12, 5.12))
    global_min = (0.0, 0.0)
    global_min_val = 0.0
    A = 10.0

    def value(self, P):
        P = np.asarray(P, dtype=float)
        x, y = P[..., 0], P[..., 1]
        A = self.A
        return (
            2 * A
            + (x ** 2 - A * np.cos(2 * np.pi * x))
            + (y ** 2 - A * np.cos(2 * np.pi * y))
        )

    def grad(self, P):
        P = np.asarray(P, dtype=float)
        x, y = P[..., 0], P[..., 1]
        A = self.A
        gx = 2 * x + A * 2 * np.pi * np.sin(2 * np.pi * x)
        gy = 2 * y + A * 2 * np.pi * np.sin(2 * np.pi * y)
        return np.stack([gx, gy], axis=-1)


class Ackley(Landscape):
    """Ackley: a nearly-flat outer plateau riddled with shallow local minima,
    dropping to a sharp funnel at the origin. Punishes optimizers that rely on a
    strong global slope -- out on the plateau the gradient is almost zero."""

    name = "Ackley (flat plateau + funnel)"
    key = "ackley"
    bounds = ((-5.0, 5.0), (-5.0, 5.0))
    global_min = (0.0, 0.0)
    global_min_val = 0.0
    a = 20.0
    b = 0.2
    c = 2 * np.pi

    def value(self, P):
        P = np.asarray(P, dtype=float)
        x, y = P[..., 0], P[..., 1]
        a, b, c = self.a, self.b, self.c
        sq = 0.5 * (x ** 2 + y ** 2)
        cos = 0.5 * (np.cos(c * x) + np.cos(c * y))
        return -a * np.exp(-b * np.sqrt(sq)) - np.exp(cos) + a + np.e

    def grad(self, P):
        P = np.asarray(P, dtype=float)
        x, y = P[..., 0], P[..., 1]
        a, b, c = self.a, self.b, self.c
        r = np.sqrt(0.5 * (x ** 2 + y ** 2))
        r_safe = np.where(r == 0, 1e-12, r)
        term1 = a * b * np.exp(-b * r) / (2.0 * r_safe)  # d/dx of -a*exp(-b*r) part
        cos = 0.5 * (np.cos(c * x) + np.cos(c * y))
        term2 = np.exp(cos) * 0.5 * c
        gx = term1 * x + term2 * np.sin(c * x)
        gy = term1 * y + term2 * np.sin(c * y)
        # at r==0 the first term -> 0 (x,y are 0 there anyway)
        gx = np.where(r == 0, 0.0, gx)
        gy = np.where(r == 0, 0.0, gy)
        return np.stack([gx, gy], axis=-1)


class Rosenbrock(Landscape):
    """Rosenbrock: a long, curved, near-flat banana valley. Unimodal, so it has
    no local-minima trap -- the challenge is the pathological *conditioning*.
    The valley floor barely descends toward (1,1), so naive gradient steps
    oscillate across the walls instead of crawling along the floor."""

    name = "Rosenbrock (narrow curved valley)"
    key = "rosenbrock"
    bounds = ((-2.0, 2.0), (-1.0, 3.0))
    global_min = (1.0, 1.0)
    global_min_val = 0.0
    a = 1.0
    b = 100.0

    def value(self, P):
        P = np.asarray(P, dtype=float)
        x, y = P[..., 0], P[..., 1]
        a, b = self.a, self.b
        return (a - x) ** 2 + b * (y - x ** 2) ** 2

    def grad(self, P):
        P = np.asarray(P, dtype=float)
        x, y = P[..., 0], P[..., 1]
        a, b = self.a, self.b
        gx = -2 * (a - x) - 4 * b * x * (y - x ** 2)
        gy = 2 * b * (y - x ** 2)
        return np.stack([gx, gy], axis=-1)


# Registry -------------------------------------------------------------------
LANDSCAPES = {
    "sphere": Sphere,
    "rastrigin": Rastrigin,
    "ackley": Ackley,
    "rosenbrock": Rosenbrock,
}


def get_landscape(key: str) -> Landscape:
    return LANDSCAPES[key]()


def all_landscapes():
    return [cls() for cls in LANDSCAPES.values()]
