"""Backward-compatible entry point; use scripts/train/run_semisup_manifest.py."""

from pathlib import Path
import runpy

from scripts.train.run_semisup_manifest import *  # noqa: F401,F403

if __name__ == "__main__":
    script = Path(__file__).resolve().parent / "scripts" / "train" / "run_semisup_manifest.py"
    runpy.run_path(str(script), run_name="__main__")
