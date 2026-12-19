"""DuetSAM: weakly supervised adaptation of segmentation foundation models."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"

# The vendored SAM2 package keeps its upstream import name (``sam2``).
if str(THIRD_PARTY_DIR) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_DIR))

__version__ = "0.1.0"
