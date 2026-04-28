from __future__ import annotations

import subprocess
import sys


def main() -> None:
    subprocess.run([sys.executable, "train.py"], check=True)
    subprocess.run([sys.executable, "simulate.py"], check=True)


if __name__ == "__main__":
    main()
