"""Command line entry point."""

import argparse
import json
import logging

from . import command


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", action="version", version="1.0.0")
    parser.add_argument(
        "action",
        choices="inspect extract ocr layout tables fields batch benchmark".split(),
    )
    parser.add_argument("--config", help="Path to JSON keyword arguments")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    config = {}
    if args.config:
        with open(args.config, encoding="utf8") as fp:
            config = json.load(fp)
    logging.info("Running %s", args.action)
    print(
        json.dumps(
            command(args.action, **config),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
