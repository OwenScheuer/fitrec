"""Command line entry point: `python -m fitrec.cli run`."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from .config import Paths
from .pipeline import run_pipeline


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run the preprocessing pipeline and report")
    run.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Directory with the raw .gz files")
    run.add_argument("--out-dir", type=Path, default=Path("data"))
    run.add_argument("--report-dir", type=Path, default=Path("reports"))
    run.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    run.add_argument("--skip-ingest", action="store_true", help="Reuse ingested Parquet files")
    run.add_argument("--skip-report", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_pipeline(
        Paths(args.raw_dir, args.out_dir, args.report_dir), args.workers,
        skip_ingest=args.skip_ingest, skip_report=args.skip_report,
    )


if __name__ == "__main__":
    main()
