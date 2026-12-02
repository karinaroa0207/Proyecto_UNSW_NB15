"""Backward-compatible entry point for the modular experiment."""

try:
    from .main import main
except ImportError:
    from main import main


if __name__ == "__main__":
    raise SystemExit(main())