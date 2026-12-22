"""Heatmap of pairwise scores, drawn as SVG with no dependencies.

Cells are coloured from white (0) to dark red (1). The diagonal is always 1.
SVG opens in any browser and is rendered inline on GitHub.
"""

from __future__ import annotations

import html
from pathlib import Path

from .checker import Report

CELL = 80          # pixel size of one square
LABEL_SPACE = 150  # room for document names
TOP_SPACE = 150    # room for rotated column names


def score_matrix(report: Report) -> tuple[list[str], list[list[float]]]:
    """Return (names, matrix) where matrix[i][j] is the score between names[i] and names[j]."""
    names = [n for n in report.documents if n not in report.skipped]
    index = {n: i for i, n in enumerate(names)}
    matrix = [[0.0] * len(names) for _ in names]
    for i in range(len(names)):
        matrix[i][i] = 1.0
    for r in report.results:
        i, j = index[r.first], index[r.second]
        matrix[i][j] = matrix[j][i] = r.score
    return names, matrix


def _colour(value: float) -> str:
    """Blend from white (0) to dark red (1)."""
    value = min(max(value, 0.0), 1.0)
    start, end = (255, 255, 255), (183, 28, 28)
    rgb = [round(s + (e - s) * value) for s, e in zip(start, end)]
    return "#%02x%02x%02x" % tuple(rgb)


def render_svg(report: Report) -> str:
    names, matrix = score_matrix(report)
    n = len(names)
    width = LABEL_SPACE + n * CELL + 20
    height = TOP_SPACE + n * CELL + 20
    esc = html.escape

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<text x="10" y="24" font-size="16" font-weight="bold">Pairwise similarity</text>',
    ]
    for j, name in enumerate(names):
        x = LABEL_SPACE + j * CELL + CELL / 2
        parts.append(
            f'<text transform="translate({x},{TOP_SPACE - 8}) rotate(-45)" font-size="12" '
            f'text-anchor="start">{esc(name)}</text>'
        )
    for i, name in enumerate(names):
        y = TOP_SPACE + i * CELL
        parts.append(
            f'<text x="{LABEL_SPACE - 8}" y="{y + CELL / 2 + 4}" font-size="12" '
            f'text-anchor="end">{esc(name)}</text>'
        )
        for j in range(n):
            x = LABEL_SPACE + j * CELL
            value = matrix[i][j]
            text_colour = "white" if value > 0.6 else "#222"
            parts.append(
                f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" fill="{_colour(value)}" '
                f'stroke="#ddd"><title>{esc(names[i])} vs {esc(names[j])}: {value:.2f}</title></rect>'
            )
            parts.append(
                f'<text x="{x + CELL / 2}" y="{y + CELL / 2 + 4}" font-size="13" '
                f'text-anchor="middle" fill="{text_colour}">{value:.2f}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def write_heatmap(report: Report, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_svg(report), encoding="utf-8")
    return path
