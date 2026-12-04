"""ChatDFT CLI entrypoint."""

from __future__ import annotations

import argparse

from chatdft.config import ConnectionManager


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chatdft")
    parser.add_argument("--connections", default=None)
    args = parser.parse_args(argv)
    _ = ConnectionManager(args.connections)
    return 0
