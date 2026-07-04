# Results summary

N = 30 trials per (landscape, algorithm). GD: 400 steps. ACO: 150 steps, 40 ants, 100x100 grid. Hybrid: ACO (150 steps) then Adam polish (200 steps).

`success` = best point landed within the per-landscape tolerance of the true global minimum (i.e. reached the global basin / escaped local minima). Success shows the point estimate with a 95% Wilson score interval.


## Sphere (convex bowl)

| Algorithm | Success [95% CI] | Best loss (mean±std) | Dist to min (mean) | Steps→conv | Fevals→conv | Total fevals |
|---|---|---|---|---|---|---|
| Ant Colony (ACO) | 100% [89–100%] | 0.005 ± 0.000 | 0.080 | 22 | 22574 | 155904 |
| Vanilla GD | 100% [89–100%] | 0.000 ± 0.000 | 0.000 | 12 | 23 | 801 |
| Momentum GD | 100% [89–100%] | 0.000 ± 0.000 | 0.000 | 5 | 10 | 801 |
| Adam | 100% [89–100%] | 0.000 ± 0.000 | 0.000 | 25 | 50 | 801 |
| Hybrid (ACO -> Adam) | 100% [89–100%] | 0.000 ± 0.000 | 0.000 | 22 | 9709 | 156305 |

## Rastrigin (many local minima)

| Algorithm | Success [95% CI] | Best loss (mean±std) | Dist to min (mean) | Steps→conv | Fevals→conv | Total fevals |
|---|---|---|---|---|---|---|
| Ant Colony (ACO) | 100% [89–100%] | 1.052 ± 0.000 | 0.075 | 33 | 33276 | 151420 |
| Vanilla GD | 0% [0–11%] | 16.815 ± 11.119 | 3.406 | — | — | 801 |
| Momentum GD | 7% [2–21%] | 13.633 ± 11.264 | 3.079 | 7 | 14 | 801 |
| Adam | 0% [0–11%] | 15.919 ± 11.798 | 3.680 | — | — | 801 |
| Hybrid (ACO -> Adam) | 100% [89–100%] | 0.000 ± 0.000 | 0.000 | 33 | 14312 | 151821 |

## Ackley (flat plateau + funnel)

| Algorithm | Success [95% CI] | Best loss (mean±std) | Dist to min (mean) | Steps→conv | Fevals→conv | Total fevals |
|---|---|---|---|---|---|---|
| Ant Colony (ACO) | 100% [89–100%] | 0.333 ± 0.000 | 0.070 | 8 | 7618 | 152116 |
| Vanilla GD | 3% [1–17%] | 8.004 ± 2.939 | 3.705 | 1 | 2 | 801 |
| Momentum GD | 20% [10–37%] | 6.055 ± 4.078 | 2.827 | 14 | 28 | 801 |
| Adam | 3% [1–17%] | 7.779 ± 2.995 | 3.666 | 1 | 2 | 801 |
| Hybrid (ACO -> Adam) | 100% [89–100%] | 0.000 ± 0.000 | 0.000 | 8 | 3276 | 152517 |

## Rosenbrock (narrow curved valley)

| Algorithm | Success [95% CI] | Best loss (mean±std) | Dist to min (mean) | Steps→conv | Fevals→conv | Total fevals |
|---|---|---|---|---|---|---|
| Ant Colony (ACO) | 100% [89–100%] | 0.001 ± 0.003 | 0.053 | 25 | 25369 | 154308 |
| Vanilla GD | 47% [30–64%] | 0.535 ± 0.901 | 0.752 | 30 | 61 | 801 |
| Momentum GD | 100% [89–100%] | 0.004 ± 0.005 | 0.121 | 84 | 168 | 801 |
| Adam | 37% [22–54%] | 1.197 ± 1.894 | 0.981 | 110 | 219 | 801 |
| Hybrid (ACO -> Adam) | 100% [89–100%] | 0.000 ± 0.000 | 0.030 | 25 | 10911 | 154709 |
