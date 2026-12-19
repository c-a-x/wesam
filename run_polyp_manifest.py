"""Backward-compatible entry point; use scripts/train/run_polyp_manifest.py."""

from scripts.train.run_polyp_manifest import *  # noqa: F401,F403

if __name__ == "__main__":
    run()
