"""Backward-compatible entry point for ``discover_jkl_blocks.py``."""

from discover_jkl_blocks import main

if __name__ == "__main__":
    print("Use `python -B discover_jkl_blocks.py` for new runs.")
    main()
