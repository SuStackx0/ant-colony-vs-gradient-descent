"""Sanity checks: analytical gradients match numeric; every algo runs."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.landscapes import all_landscapes
from src.gd import make_gd, GD_ALGOS
from src.aco import ACO
from src.hybrid import HybridACOGD

rng = np.random.default_rng(0)

print("== gradient check (analytical vs central-difference) ==")
for L in all_landscapes():
    (xmn, xmx), (ymn, ymx) = L.bounds
    pts = np.column_stack([rng.uniform(xmn, xmx, 200), rng.uniform(ymn, ymx, 200)])
    ga = L.grad(pts)
    gn = L.grad_numeric(pts)
    err = np.max(np.abs(ga - gn))
    rel = err / (np.max(np.abs(gn)) + 1e-9)
    print(f"  {L.key:11s} max abs err={err:.2e} rel={rel:.2e}  {'OK' if rel < 1e-3 else 'FAIL'}")
    assert rel < 1e-3, f"gradient mismatch for {L.key}"

print("\n== GD runs ==")
for L in all_landscapes():
    for algo in GD_ALGOS:
        opt = make_gd(algo, L, max_steps=300)
        x0 = np.array([rng.uniform(xmn, xmx), rng.uniform(ymn, ymx)])
        t = opt.run(x0, rng=rng)
        assert np.isfinite(t.final_loss), f"{algo} on {L.key} diverged"
        print(f"  {L.key:11s} {algo:12s} final={t.final_loss:9.4f} fevals={t.fevals}")

print("\n== ACO runs ==")
for L in all_landscapes():
    aco = ACO(L, max_steps=120)
    t = aco.run(rng=np.random.default_rng(1))
    print(f"  {L.key:11s} aco          best={t.best_loss:9.4f} at {t.meta['best_pos']} fevals={t.fevals}")

print("\n== Hybrid (ACO -> Adam) runs ==")
for L in all_landscapes():
    hy = HybridACOGD(L, aco_steps=120)
    t = hy.run(rng=np.random.default_rng(2))
    # the hybrid should never do worse than its own ACO phase
    assert t.best_loss <= t.meta["handoff_loss"] + 1e-9, f"hybrid worse than ACO on {L.key}"
    print(f"  {L.key:11s} hybrid       ACO-handoff={t.meta['handoff_loss']:8.4f} "
          f"-> final={t.best_loss:9.4f} at {tuple(round(v,3) for v in t.meta['best_pos'])} "
          f"fevals={t.fevals}")

print("\nSMOKE TEST PASSED")
