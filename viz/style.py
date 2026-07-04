"""
Shared plotting style.

Categorical colors: the Okabe-Ito palette -- the standard colorblind-safe
qualitative set. Hues are assigned to algorithms in a FIXED order (never cycled),
so an algorithm is the same color in every figure. ACO gets vermillion (it's the
protagonist); the three GD variants get blue / green / purple. Hybrid gets black
-- it's built from the other four, so it visually reads as "the composite one".
"""
import matplotlib

matplotlib.use("Agg")  # headless: we only save files
import matplotlib.pyplot as plt

# Okabe-Ito (colorblind-safe)
COLORS = {
    "aco":         "#D55E00",  # vermillion
    "gd_vanilla":  "#0072B2",  # blue
    "gd_momentum": "#009E73",  # bluish green
    "adam":        "#CC79A7",  # reddish purple
    "hybrid":      "#000000",  # black
}
LABELS = {
    "aco": "Ant Colony (ACO)",
    "gd_vanilla": "Vanilla GD",
    "gd_momentum": "Momentum GD",
    "adam": "Adam",
    "hybrid": "Hybrid (ACO->Adam)",
}
ALGO_ORDER = ["aco", "gd_vanilla", "gd_momentum", "adam", "hybrid"]

INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#d9d9d9"


def apply_rc():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "figure.dpi": 110,
    })
