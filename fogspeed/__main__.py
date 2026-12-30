"""Recompute the four-policy results from the released traces."""

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--json", action="store_true", help="Write the four-policy counts as JSON")
    modes.add_argument("--archive", action="store_true", help="Print the original three-policy report")
    args = parser.parse_args()
    if args.archive:
        from .report import report

        report()
        return

    from .overview import display, overview

    result = overview()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)


if __name__ == "__main__":
    main()
