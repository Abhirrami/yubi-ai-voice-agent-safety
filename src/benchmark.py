"""Reproducible benchmark CLI.

Runs the async audit engine over configurable workloads and writes genuine
JSON + CSV reports under reports/. Capacity figures are labelled projections,
never measured concurrency.

Usage:
    python -m src.benchmark --calls 1000 --workers 8 --turns-per-call 9
    python -m src.benchmark --calls 10000 --workers 16 --out reports/big
"""

import argparse
import asyncio
import csv
import json
import logging
import time
from pathlib import Path

from src.engine import run_benchmark
from src.store import AuditStore

log = logging.getLogger("yubi.benchmark")


def write_reports(summary: dict, store: AuditStore, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"benchmark_{stamp}.json"
    csv_path = out_dir / f"benchmark_{stamp}.csv"

    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["call_id", "turn_number", "speaker", "status", "violated_rules",
             "risk_score", "latency_ms", "text_masked"]
        )
        for r in store.query(limit=1_000_000):
            writer.writerow(
                [r["call_id"], r["turn_number"], r["speaker"], r["status"],
                 "|".join(r["violated_rules"]), r["risk_score"],
                 r["latency_ms"], r["text_masked"]]
            )
    return json_path, csv_path


async def _main(args: argparse.Namespace) -> dict:
    store = AuditStore(maxlen=500_000)
    summary = await run_benchmark(
        num_calls=args.calls,
        num_workers=args.workers,
        queue_maxsize=args.queue_maxsize,
        turns_per_call=args.turns_per_call,
        store=store,
    )
    json_path, csv_path = write_reports(summary, store, Path(args.out))
    print(f"\nJSON report: {json_path}")
    print(f"CSV  report: {csv_path}")
    return summary


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi voice-safety benchmark")
    parser.add_argument("--calls", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--queue-maxsize", type=_positive_int, default=1024,
                        help="bounded queue capacity per worker (default: 1024)")
    parser.add_argument("--turns-per-call", type=int, default=None,
                        help="normalize every call to this many turns")
    parser.add_argument("--out", type=str, default="reports")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(_main(args))


if __name__ == "__main__":
    main()
