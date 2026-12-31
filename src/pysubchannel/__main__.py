"""Allows running the PySubchannel CLI via ``python -m pysubchannel ...``."""

from __future__ import annotations

from pysubchannel.io.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
