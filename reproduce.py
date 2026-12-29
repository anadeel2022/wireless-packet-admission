"""Regenerate all numerical evidence and vector figures, or select one stage."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = ("experiment", "analysis", "design", "policy", "decompose",
          "network", "drift", "replay", "old_flow", "numerics", "verify",
          "quotas", "allocation", "classification", "profiles", "dispatch", "benchmark_checks", "persistence", "independent_audit", "replay_blocks", "plot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "figures", "validate", "comparisons", "field", *STAGES),
                        default="all", nargs="?")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run Python without optimization to retain all checks.")
    stages = {"all": STAGES, "figures": ("plot",),
              "comparisons": ("quotas", "allocation", "classification", "profiles", "dispatch","benchmark_checks","persistence","plot"),
              "validate": ("numerics", "verify", "benchmark_checks", "independent_audit")}.get(args.stage, (args.stage,))
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONUTF8="1")
    for name in stages:
        print(f"Running {name}.py", flush=True)
        subprocess.run([sys.executable, str(ROOT / "code" / (name + ".py"))],
                       cwd=ROOT, env=env, check=True)
    print("Completed " + ", ".join(stages))


if __name__ == "__main__":
    main()
