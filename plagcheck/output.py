"""Writing reports: CSV summary, JSON (full detail) and a self-contained HTML page."""

from __future__ import annotations

import csv
import html
import json
from datetime import datetime
from pathlib import Path

from .checker import Report
from .heatmap import render_svg

_BADGE_COLORS = {"HIGH": "#b71c1c", "MEDIUM": "#e65100", "LOW": "#f9a825", "NONE": "#2e7d32"}
_CSV_FIELDS = ["first", "second", "score", "verdict", "cosine", "containment", "edit", "coverage"]


def _write(path: str | Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def console_table(report: Report) -> str:
    header = f"{'First':<30}{'Second':<30}{'Score':>7}{'Cos':>7}{'Cont':>7}{'Edit':>7}  Verdict"
    lines = [header, "-" * len(header)]
    for r in report.results:
        lines.append(
            f"{r.first[:29]:<30}{r.second[:29]:<30}{r.score:>7.2f}{r.cosine:>7.2f}"
            f"{r.containment:>7.2f}{r.edit:>7.2f}  {r.verdict}"
        )
    for name, reason in report.skipped.items():
        lines.append(f"[skipped] {name}: {reason}")
    return "\n".join(lines)


def write_csv(report: Report, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for r in report.results:
            writer.writerow({k: getattr(r, k) for k in _CSV_FIELDS})
    return path


def write_json(report: Report, path: str | Path) -> Path:
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "settings": report.settings,
        "skipped": report.skipped,
        "results": [r.as_dict() for r in report.results],
    }
    return _write(path, json.dumps(payload, indent=2))


def write_html(report: Report, path: str | Path) -> Path:
    esc = html.escape

    summary_rows = []
    for r in report.results:
        badge = f"<span class='badge' style='background:{_BADGE_COLORS[r.verdict]}'>{r.verdict}</span>"
        summary_rows.append(
            f"<tr><td>{esc(r.first)}</td><td>{esc(r.second)}</td><td><b>{r.score:.2f}</b></td>"
            f"<td>{r.cosine:.2f}</td><td>{r.containment:.2f}</td><td>{r.edit:.2f}</td><td>{badge}</td></tr>"
        )

    evidence = []
    for r in report.results:
        if r.verdict == "NONE":
            continue
        if r.matches:
            rows = "".join(
                f"<tr><td>{esc(m.sentence)}</td><td>{esc(m.counterpart)}</td>"
                f"<td>{m.similarity:.0%}</td></tr>"
                for m in r.matches
            )
            body = (
                "<table><tr><th>Sentence in " + esc(r.first) + "</th><th>Closest sentence in "
                + esc(r.second) + "</th><th>Similarity</th></tr>" + rows + "</table>"
            )
        else:
            body = "<p><i>No single sentence matched closely. The overlap is spread across the text.</i></p>"
        evidence.append(
            f"<h3>{esc(r.first)} vs {esc(r.second)}</h3>"
            f"<p>{r.coverage:.0%} of the sentences in <b>{esc(r.first)}</b> have a close match.</p>{body}"
        )

    skipped = "".join(f"<li>{esc(n)}: {esc(why)}</li>" for n, why in report.skipped.items())
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Similarity report</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 980px; margin: 2rem auto; color: #222; }}
table {{ border-collapse: collapse; width: 100%; margin: 0 0 1.5rem; }}
th, td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: left; vertical-align: top; font-size: 14px; }}
th {{ background: #f3f3f3; }}
.badge {{ color: #fff; border-radius: 10px; padding: 2px 9px; font-size: 12px; }}
</style></head><body>
<h1>Similarity report</h1>
<p>Generated {datetime.now():%Y-%m-%d %H:%M}. Scores run from 0 to 1. A high score is evidence to review, not proof.</p>
<h2>Heatmap</h2>
{render_svg(report)}
<h2>Summary</h2>
<table><tr><th>First</th><th>Second</th><th>Score</th><th>Cosine</th><th>Containment</th><th>Edit</th><th>Verdict</th></tr>
{''.join(summary_rows)}</table>
{'<h2>Skipped</h2><ul>' + skipped + '</ul>' if skipped else ''}
<h2>Evidence</h2>
{''.join(evidence) or '<p>No pair reached LOW.</p>'}
<p><code>{esc(json.dumps(report.settings))}</code></p>
</body></html>"""
    return _write(path, doc)
