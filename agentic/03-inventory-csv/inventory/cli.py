import argparse

from . import report
from .store import DEFAULT_PATH, Store


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="inventory")
    parser.add_argument("--data", default=DEFAULT_PATH)
    args = parser.parse_args(argv)
    print(report.summary(Store.load(args.data)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
