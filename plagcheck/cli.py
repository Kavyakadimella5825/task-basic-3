"""Command line: python -m plagcheck <path> [options]

Exit codes: 0 = ok, 1 = a pair reached --fail-on, 2 = usage or input error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .checker import Checker, Cutoffs
from .heatmap import write_heatmap
from .output import console_table, write_csv, write_html, write_json
from .text import load_folder


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="plagcheck", description="Find similar or copied text between documents.")
    p.add_argument("path", help="a folder of documents, or a single file")
    p.add_argument("--target", help="compare only this file against all the others")
    p.add_argument("--against", metavar="SOURCES", help="check the path against a separate folder of reference sources")
    p.add_argument("--ext", nargs="+", default=[".txt", ".md"], help="extensions to load (default: .txt .md)")
    p.add_argument("--n", type=int, default=3, help="word n-gram size (default: 3)")
    p.add_argument("--low", type=float, default=0.20, help="LOW cutoff (default: 0.20)")
    p.add_argument("--medium", type=float, default=0.45, help="MEDIUM cutoff (default: 0.45)")
    p.add_argument("--high", type=float, default=0.70, help="HIGH cutoff (default: 0.70)")
    p.add_argument("--stopwords", action="store_true", help="ignore common words such as 'the' and 'of'")
    p.add_argument("--sentence-cutoff", type=float, default=0.80, help="sentence match cutoff, 0-1 (default: 0.80)")
    p.add_argument("--fail-on", choices=["LOW", "MEDIUM", "HIGH"], help="exit 1 if a pair reaches this verdict")
    p.add_argument("--out", default="reports", help="output folder (default: reports)")
    p.add_argument("--no-files", action="store_true", help="print the table only, write no files")
    p.add_argument("--no-heatmap", action="store_true", help="do not write heatmap.svg")
    return p


def _extensions(values: list[str]) -> tuple[str, ...]:
    cleaned = []
    for value in values:
        bare = value.strip().lstrip(".").lower()
        if not bare:
            raise ValueError(f"invalid file extension: {value!r}")
        cleaned.append("." + bare)
    return tuple(cleaned)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        documents = load_folder(args.path, _extensions(args.ext))
        checker = Checker(
            n=args.n,
            cutoffs=Cutoffs(args.low, args.medium, args.high),
            drop_stopwords=args.stopwords,
            sentence_cutoff=args.sentence_cutoff,
        )
        if args.against:
            if args.target:
                raise ValueError("--target and --against cannot be used together")
            sources = load_folder(args.against, _extensions(args.ext))
            left = Path(args.path).name or "submitted"
            right = Path(args.against).name or "source"
            if right == left:
                right += "-sources"
            report = checker.compare_across(
                {f"{left}/{k}": v for k, v in documents.items()},
                {f"{right}/{k}": v for k, v in sources.items()},
            )
        else:
            report = checker.compare(documents, target=args.target)
    except (FileNotFoundError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(console_table(report))
    print(f"\n{len(report.results)} pair(s) compared, {len(report.at_least('MEDIUM'))} at MEDIUM or above.")

    if not args.no_files:
        out = Path(args.out)
        written = [
            write_csv(report, out / "summary.csv"),
            write_json(report, out / "details.json"),
            write_html(report, out / "report.html"),
        ]
        if not args.no_heatmap and not args.against:
            written.append(write_heatmap(report, out / "heatmap.svg"))
        print("Saved: " + ", ".join(str(w) for w in written))

    if args.fail_on and report.at_least(args.fail_on):
        print(f"FAIL: {len(report.at_least(args.fail_on))} pair(s) at {args.fail_on} or above.", file=sys.stderr)
        return 1
    return 0
