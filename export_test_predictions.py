"""Backward-compatible entry point; use scripts/export_test_predictions.py."""

from scripts.export_test_predictions import *  # noqa: F401,F403

if __name__ == "__main__":
    export(parse_args())
