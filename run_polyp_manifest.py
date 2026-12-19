"""Backward-compatible entry point; use scripts/run_polyp_manifest.py."""

from scripts.run_polyp_manifest import *  # noqa: F401,F403

if __name__ == "__main__":
    run()
