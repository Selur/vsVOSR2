"""Command line: `python -m vsvosr2 download [--model-dir DIR]`."""

from __future__ import annotations

import argparse

from . import download


def main() -> int:
    parser = argparse.ArgumentParser(prog="vsvosr2")
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download", help="download the missing model files")
    dl.add_argument("--model-dir", default=None)
    args = parser.parse_args()
    download(args.model_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
