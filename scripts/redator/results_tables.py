"""Build an HTML page with one metrics table per scored run (aggregates only, no document text or answers).

Usage:
    uv run -q --no-project --with pandas --with pyarrow python scripts/redator/results_tables.py OUT.html \
        "Title A=path/to/scored-a.parquet" "Title B=path/to/scored-b.parquet"
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd


def _rows(frame: pd.DataFrame) -> list[tuple[str, str, int, float]]:
    correct = frame["acerto"].fillna(0).astype(int)
    rows = [("Overall", "all", len(frame), correct.mean())]
    for column, label in (("categoria", "Category"), ("gold_source", "Gold source"), ("gold_tier", "Gold tier")):
        for value, group in correct.groupby(frame[column].fillna("—")):
            rows.append((label, str(value), len(group), group.mean()))
    return rows


def _table(title: str, frame: pd.DataFrame) -> str:
    answer = frame["model_answer"].fillna("").str.strip()
    method = frame["acerto_metodo"].fillna("not scored")
    exact = int((method == "exato").sum())
    judged = method == "judge"
    facts = [
        f"{frame['id'].nunique():,} documents · {len(frame):,} questions",
        f"N/A answers: {(answer.str.upper() == 'N/A').sum():,} ({(answer.str.upper() == 'N/A').mean():.1%})",
        (f"Exact match: {exact:,} · judged: {int(judged.sum()):,} "
        f"(judge said correct: {int(frame.loc[judged, 'acerto'].fillna(0).sum()):,})"
        f" · not scored: {int(frame['acerto'].isna().sum()):,}"),
    ]
    body = []
    previous = None
    for group, value, n, accuracy in _rows(frame):
        head = html.escape(group) if group != previous else ""
        previous = group
        body.append(
            f"<tr class='{'overall' if group == 'Overall' else ''}'><th scope='row'>{head}</th>"
            f"<td>{html.escape(value)}</td><td class='num'>{n:,}</td>"
            f"<td class='num'>{accuracy:.1%}</td>"
            f"<td><span class='bar' style='width:{accuracy * 100:.1f}%'></span></td></tr>"
        )
    return (
        f"<section><h2>{html.escape(title)}</h2><p class='facts'>{'<br>'.join(facts)}</p>"
        "<table><thead><tr><th>Breakdown</th><th>Value</th><th class='num'>n</th>"
        "<th class='num'>Accuracy</th><th></th></tr></thead><tbody>" + "".join(body) + "</tbody></table></section>"
    )


def main(argv: list[str]) -> int:
    out, specs = Path(argv[0]), argv[1:]
    sections = []
    for spec in specs:
        title, path = spec.rsplit("=", 1)
        sections.append(_table(title, pd.read_parquet(path)))
    style = """
    body{font:14px/1.45 var(--font-sans,system-ui,sans-serif);color:var(--foreground,#1a1a1a)}
    h1{font-size:16px;margin:0 0 4px} .sub{color:var(--muted-foreground,#555);margin:0 0 18px;font-size:13px}
    section{margin-bottom:26px} h2{font-size:14px;margin:0 0 6px}
    .facts{color:var(--muted-foreground,#444);margin:0 0 8px;font-size:12.5px}
    table{border-collapse:collapse;width:100%} th,td{padding:4px 10px;text-align:left;
      border-bottom:1px solid var(--border,#e3e3e3)}
    thead th{border-bottom:2px solid var(--muted-foreground,#999);font-weight:600}
    tbody th{font-weight:600} .num{text-align:right;font-variant-numeric:tabular-nums}
    tr.overall td,tr.overall th{font-weight:700;background:var(--accent-surface,#f4f6fa)}
    td:last-child{width:30%} .bar{display:block;height:10px;background:var(--chart-1,#0072B2);border-radius:2px}
    """
    out.write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><title>Redator gold results</title><style>{style}</style>"
        "</head><body><h1>redator-test-gold — DeepSeek Flash judge</h1>"
        "<p class='sub'>Accuracy = exact match (strip/upper) or judge SIM; empty or unscored counts as wrong.</p>"
        + "".join(sections) + "</body></html>",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
