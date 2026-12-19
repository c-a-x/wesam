"""Repository-level paths shared by DuetSAM modules."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "assets"
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LEGACY_OUTPUT_DIR = OUTPUT_DIR / "legacy"
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"


def resolve_project_path(path: str | Path) -> Path:
    """Resolve a repository-relative path without changing the process cwd."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path
