import argparse
from pathlib import Path

from miniserve.bench.bandwidth import probe_bandwidth
from miniserve.bench.records import RecordWriter
from miniserve.device import DEVICE_NAMES, open_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True, choices=DEVICE_NAMES)
    parser.add_argument("--gb", required=True, type=float)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    result = probe_bandwidth(open_device(args.device), int(args.gb * 1e9), args.reps)
    with RecordWriter(args.out) as writer:
        writer.write("bandwidth", device=args.device, **result)
    print(result)


if __name__ == "__main__":
    main()
