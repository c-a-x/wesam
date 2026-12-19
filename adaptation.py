"""Backward-compatible entry point for the DuetSAM training engine."""

from duetsam import adaptation as _impl

globals().update({name: value for name, value in vars(_impl).items() if not name.startswith("__")})

if __name__ == "__main__":
    _impl.cli()
