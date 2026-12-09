"""Run the complete data-science / training pipeline in order.

    python scripts/run_pipeline.py                 # everything
    python scripts/run_pipeline.py --from train_ml # resume from a stage
    python scripts/run_pipeline.py --only eda

Stages: download -> prepare -> eda -> train_ml (Random Forest + baselines) -> train_tf (TensorFlow neural network) -> compare
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    ("download", [sys.executable, "scripts/download_dataset.py"]),
    ("prepare", [sys.executable, "-m", "data_science.preprocessing.prepare"]),
    ("eda", [sys.executable, "-m", "data_science.eda.run_eda"]),
    ("train_ml", [sys.executable, "-m", "data_science.training.train_ml"]),
    ("train_tf", [sys.executable, "-m", "deep_learning.tensorflow_model.train_tf"]),
    ("compare", [sys.executable, "-m", "data_science.evaluation.compare_models"]),
]


def main() -> int:
    names = [n for n, _ in STAGES]
    p = argparse.ArgumentParser()
    p.add_argument("--from", dest="start", choices=names, default=names[0])
    p.add_argument("--only", choices=names)
    args = p.parse_args()
    selected = [s for s in STAGES if (s[0] == args.only if args.only else names.index(s[0]) >= names.index(args.start))]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    for name, cmd in selected:
        print(f"\n=== {name} ===", flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=ROOT, env=env)
        print(f"=== {name} finished in {time.time() - t0:.0f}s (exit {rc}) ===", flush=True)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
