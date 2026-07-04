"""
One command to reproduce everything:

    python run_all.py

Runs the smoke test, the full experiment harness (N trials x all algos x all
landscapes), then generates every figure and animation. Outputs land in
results/ (data + figures).
"""
import subprocess
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

STEPS = [
    ("Sanity checks", ["experiments/smoke_test.py"]),
    ("Experiments + statistics", ["experiments/run_experiments.py"]),
    ("Static figures", ["viz/plots.py"]),
    ("Race animations (GIFs) + stills", ["viz/animate.py"]),
]


def main():
    for title, cmd in STEPS:
        print(f"\n{'='*70}\n>>> {title}\n{'='*70}", flush=True)
        r = subprocess.run([PY, *cmd], cwd=HERE)
        if r.returncode != 0:
            print(f"\n!!! step failed: {title}", file=sys.stderr)
            sys.exit(r.returncode)
    print(f"\n{'='*70}\nAll done. See results/summary.md and results/figures/.\n{'='*70}")


if __name__ == "__main__":
    main()
