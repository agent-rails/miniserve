import argparse
import csv
from pathlib import Path

from miniserve.bench.analysis import SUMMARY_FIELDS, graph_mismatches, require_complete, summarize
from miniserve.bench.grid import default_cells, schedule
from miniserve.bench.records import read_records
from miniserve.config import PINNED_MODELS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--models", nargs="+", required=True, choices=list(PINNED_MODELS))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    paths = sorted(args.results_dir.glob("*.jsonl"))
    if not paths:
        raise ValueError(f"{args.results_dir} holds no .jsonl files")
    records = [record for path in paths for record in read_records(path)]
    require_complete(schedule(tuple(args.models), default_cells(), args.reps, args.seed), records)

    rows = summarize(records)
    with args.out.open("w", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows written to {args.out}")
    print(f"graph steps whose logits differ from eager: {graph_mismatches(records)}")


if __name__ == "__main__":
    main()
