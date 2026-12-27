"""Download PneumoniaMNIST into a local data directory."""

from __future__ import annotations

import argparse
from pathlib import Path

from calibration_medmnist.data import download_pneumoniamnist


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    print(download_pneumoniamnist(args.root))


if __name__ == "__main__":
    main()
