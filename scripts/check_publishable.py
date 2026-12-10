import argparse
import getpass
import socket
import sys
from pathlib import Path

from miniserve.bench.publishable import scan_tree


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--forbid", action="append", default=[])
    args = parser.parse_args()

    leaks = scan_tree(args.dir, (socket.gethostname(), getpass.getuser(), *args.forbid))
    for name, found in leaks.items():
        print(f"{name}: {', '.join(found)}")
    if leaks:
        sys.exit(f"{len(leaks)} files are not publishable")
    print("no identifying strings found")


if __name__ == "__main__":
    main()
