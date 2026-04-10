"""Standalone HTML report generator for realworld benchmarks.

Generates a self-contained HTML file with inline CSS and Canvas-based charts.
No external dependencies required.

Usage:
    from loca_llama.realworld.realworld_report import generate_realworld_report
    path = generate_realworld_report()
    print(f"Report saved to {path}")
"""

from __future__ import annotations

import html
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loca_llama.benchmark_results import load_results, BenchmarkRecord
from loca_llama.realworld.types import CATEGORY_WEIGHTS


# ── Constants ─────────────────────────────────────────────────────────────

REPORTS_DIR = Path.home() / ".loca-llama" / "reports"

# Ordered list of categories (excluding "contamination" — handled separately)
SCORE_CATEGORIES = [k for k in CATEGORY_WEIGHTS if k != "contamination"]
ALL_CATEGORIES = list(CATEGORY_WEIGHTS.keys())

COLORS = [
    "#7aa2f7", "#9ece6a", "#f7768e", "#ff9e64",
    "#bb9af7", "#7dcfff", "#e0af68", "#73daca",
]


# ── Data Model ────────────────────────────────────────────────────────────


@dataclass
class RealworldModelData:
    """Aggregated realworld benchmark data for a single model."""

    model: str
    runtime: str = ""
    hardware: str = ""
    overall_score: float = 0.0
    pass_rate: float = 0.0
    by_category: dict[str, float] = field(default_factory=dict)
    tasks: list[dict[str, Any]] = field(default_factory=list)
    contamination: list[dict[str, Any]] = field(default_factory=list)
    timestamp: float = 0.0


# ── Data Loading ──────────────────────────────────────────────────────────


def _compute_weighted_score(by_category: dict[str, float]) -> float:
    """Compute weighted overall score from per-category scores using CATEGORY_WEIGHTS."""
    total_weight = 0
    weighted_sum = 0.0
    for cat, weight in CATEGORY_WEIGHTS.items():
        if cat in by_category:
            weighted_sum += by_category[cat] * weight
            total_weight += weight
    if total_weight == 0:
        return 0.0
    return weighted_sum / total_weight


def load_realworld_data(
    models: list[str] | None = None,
    limit: int = 100,
) -> list[RealworldModelData]:
    """Load realworld benchmark records, returning one entry per model (latest)."""
    records = load_results(type_filter="realworld", model_filter=None, limit=limit)
    if not records:
        return []

    # Group by model, keep latest per model
    latest: dict[str, BenchmarkRecord] = {}
    for rec in records:
        if models and not any(m.lower() in rec.model.lower() for m in models):
            continue
        if rec.model not in latest:
            latest[rec.model] = rec
        # load_results returns newest first, so first entry per model is already latest

    result: list[RealworldModelData] = []
    for model_name, rec in latest.items():
        qs = rec.quality_scores or {}
        by_cat = qs.get("by_category", {})
        contamination = qs.get("contamination", [])
        tasks = qs.get("tasks", [])
        pass_rate = qs.get("pass_rate", 0.0)

        overall = _compute_weighted_score(by_cat)

        entry = RealworldModelData(
            model=model_name,
            runtime=rec.runtime,
            hardware=rec.hardware,
            overall_score=overall,
            pass_rate=pass_rate,
            by_category=by_cat,
            tasks=tasks,
            contamination=contamination if isinstance(contamination, list) else [],
            timestamp=rec.timestamp,
        )
        result.append(entry)

    # Sort by overall score descending
    result.sort(key=lambda m: m.overall_score, reverse=True)
    return result


# ── Section Builders ──────────────────────────────────────────────────────


def _score_class(value: float) -> str:
    """Return CSS class based on score (0-1 scale)."""
    if value >= 0.8:
        return "score-high"
    if value >= 0.5:
        return "score-mid"
    return "score-low"


def _section_leaderboard(models: list[RealworldModelData]) -> str:
    """Leaderboard table sorted by weighted overall score."""
    cat_headers = "".join(
        f"<th>{html.escape(c.replace('_', ' ').title())}</th>"
        for c in SCORE_CATEGORIES
    )

    rows = ""
    for rank, m in enumerate(models, start=1):
        badge = " &#9733;" if rank == 1 else ""
        model_safe = html.escape(m.model[:50])
        o_cls = _score_class(m.overall_score)
        overall_cell = f'<td class="{o_cls}"><strong>{m.overall_score:.0%}</strong></td>'

        cat_cells = ""
        for cat in SCORE_CATEGORIES:
            score = m.by_category.get(cat, -1.0)
            if score < 0:
                cat_cells += '<td class="na">—</td>'
            else:
                cls = _score_class(score)
                cat_cells += f'<td class="{cls}">{score:.0%}</td>'

        pr_cls = _score_class(m.pass_rate)
        pass_cell = f'<td class="{pr_cls}">{m.pass_rate:.0%}</td>'

        rows += (
            f'<tr>'
            f'<td class="rank-cell">{rank}</td>'
            f'<td class="model-name">{model_safe}{badge}</td>'
            f'{overall_cell}'
            f'{cat_cells}'
            f'{pass_cell}'
            f'</tr>\n'
        )

    return f"""
<h2>Leaderboard</h2>
<div class="heatmap-wrapper">
<table id="leaderboard">
  <thead><tr>
    <th>#</th>
    <th>Model</th>
    <th>Overall</th>
    {cat_headers}
    <th>Pass Rate</th>
  </tr></thead>
  <tbody>{rows}</tbody>
</table>
</div>
"""


def _section_heatmap(models: list[RealworldModelData]) -> str:
    """Category heatmap: rows = categories, columns = models."""
    if not models:
        return ""

    model_headers = "".join(
        f"<th class='model-col-header'>{html.escape(m.model[:20])}</th>"
        for m in models
    )

    rows_html = ""
    for cat in ALL_CATEGORIES:
        cat_label = html.escape(cat.replace("_", " ").title())
        weight = CATEGORY_WEIGHTS.get(cat, 0)

        cells = ""
        for m in models:
            score = m.by_category.get(cat, -1.0)
            if score < 0:
                cells += '<td class="hm-cell hm-na" title="No data">—</td>'
            else:
                if score >= 0.8:
                    color_cls = "hm-high"
                elif score >= 0.5:
                    color_cls = "hm-mid"
                else:
                    color_cls = "hm-low"
                tip = html.escape(f"{m.model[:25]} / {cat}: {score:.0%}")
                cells += f'<td class="hm-cell {color_cls}" title="{tip}">{score:.0%}</td>'

        rows_html += (
            f'<tr>'
            f'<td class="model-name">{cat_label}</td>'
            f'<td class="weight-cell">{weight}%</td>'
            f'{cells}'
            f'</tr>\n'
        )

    return f"""
<h2>Category Heatmap</h2>
<div class="legend" style="margin-bottom:0.75rem">
  <span class="legend-item"><span class="legend-swatch" style="background:#22c55e"></span> &ge;80%</span>
  <span class="legend-item"><span class="legend-swatch" style="background:#eab308"></span> 50&ndash;80%</span>
  <span class="legend-item"><span class="legend-swatch" style="background:#ef4444"></span> &lt;50%</span>
</div>
<div class="heatmap-wrapper">
<table class="heatmap-table category-heatmap">
  <thead><tr>
    <th>Category</th>
    <th>Weight</th>
    {model_headers}
  </tr></thead>
  <tbody>{rows_html}</tbody>
</table>
</div>
"""


def _section_radar(models: list[RealworldModelData]) -> str:
    """One radar chart per model, drawn via Canvas."""
    if not models:
        return ""

    canvases = ""
    for i, m in enumerate(models):
        canvas_id = f"radar_{i}"
        model_safe = html.escape(m.model[:40])
        canvases += f"""
  <div class="chart-box">
    <h3>{model_safe}</h3>
    <canvas id="{canvas_id}" style="height:260px"></canvas>
  </div>"""

    return f"""
<h2>Category Radar Charts</h2>
<div class="charts radar-grid">
{canvases}
</div>
"""


def _section_contamination(models: list[RealworldModelData]) -> str:
    """Contamination panel — only shown when contamination data exists."""
    rows = ""
    for m in models:
        if not m.contamination:
            continue
        model_safe = html.escape(m.model[:40])
        for entry in m.contamination:
            bench = html.escape(str(entry.get("benchmark", "")))
            std = entry.get("standard_score", 0.0)
            var = entry.get("variant_score", 0.0)
            delta = var - std
            abs_delta = abs(delta)
            if abs_delta < 0.05:
                delta_cls = "score-high"
            elif abs_delta < 0.15:
                delta_cls = "score-mid"
            else:
                delta_cls = "score-low"
            sign = "+" if delta >= 0 else ""
            rows += (
                f'<tr>'
                f'<td class="model-name">{model_safe}</td>'
                f'<td>{bench}</td>'
                f'<td>{std:.0%}</td>'
                f'<td>{var:.0%}</td>'
                f'<td class="{delta_cls}">{sign}{delta:.0%}</td>'
                f'</tr>\n'
            )

    if not rows:
        return ""

    return f"""
<h2>Contamination Analysis</h2>
<p class="section-desc">Delta &lt; 5% indicates clean results; &ge;15% may indicate contamination.</p>
<table>
  <thead><tr>
    <th>Model</th><th>Benchmark</th>
    <th>Standard Score</th><th>Variant Score</th><th>Delta</th>
  </tr></thead>
  <tbody>{rows}</tbody>
</table>
"""


def _section_task_details(models: list[RealworldModelData]) -> str:
    """Expandable per-model task detail sections using <details> elements."""
    if not models:
        return ""

    cards_html = ""
    for m in models:
        model_safe = html.escape(m.model)
        o_cls = _score_class(m.overall_score)
        runtime_safe = html.escape(m.runtime or "unknown")

        task_rows = ""
        for task in m.tasks:
            tname = html.escape(str(task.get("name", "")))
            tcat = html.escape(str(task.get("category", "")))
            tscore = task.get("score", 0.0)
            ttps = task.get("speed_tps", task.get("tps", 0.0))
            terr = html.escape(str(task.get("error", "") or ""))
            t_cls = _score_class(tscore)
            tps_str = f"{ttps:.1f}" if ttps else "—"
            err_str = f'<span class="score-low">{terr[:60]}</span>' if terr else ""
            task_rows += (
                f'<tr>'
                f'<td class="model-name">{tname}</td>'
                f'<td>{tcat}</td>'
                f'<td class="{t_cls}">{tscore:.0%}</td>'
                f'<td>{tps_str}</td>'
                f'<td>{err_str}</td>'
                f'</tr>\n'
            )

        tasks_table = ""
        if task_rows:
            tasks_table = f"""
<table style="margin-top:0.75rem">
  <thead><tr>
    <th>Task</th><th>Category</th><th>Score</th><th>TPS</th><th>Error</th>
  </tr></thead>
  <tbody>{task_rows}</tbody>
</table>"""
        else:
            tasks_table = "<p>No task details available.</p>"

        cards_html += (
            f'<details class="model-card">'
            f'<summary>'
            f'<span class="model-name">{model_safe}</span> '
            f'<span class="{o_cls}">Score: {m.overall_score:.0%}</span> '
            f'<span class="runtime-label">{runtime_safe}</span>'
            f'</summary>'
            f'<div class="card-body">{tasks_table}</div>'
            f'</details>\n'
        )

    return f"""
<h2>Task Details</h2>
{cards_html}
"""


# ── CSS ───────────────────────────────────────────────────────────────────


def _report_css() -> str:
    return """<style>
  :root {
    --bg: #1a1a2e; --surface: #16213e; --surface2: #0f3460;
    --text: #e0e0e0; --text-dim: #8892b0; --accent: #00d4ff;
    --green: #22c55e; --green-bg: rgba(34,197,94,0.15);
    --red: #ef4444; --red-bg: rgba(239,68,68,0.15);
    --yellow: #eab308; --yellow-bg: rgba(234,179,8,0.15);
    --border: #2a2a4a; --border-light: #3a3a5a;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Inter', sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.6;
    max-width: 1400px; margin: 0 auto; padding: 2rem;
  }
  .header { margin-bottom: 2rem; }
  h1 { font-size: 1.75rem; font-weight: 700; color: var(--accent); margin-bottom: 0.5rem; }
  .meta { display: flex; gap: 1.5rem; color: var(--text-dim); font-size: 0.85rem; flex-wrap: wrap; }
  h2 {
    font-size: 1.15rem; font-weight: 600; color: var(--accent);
    margin: 2rem 0 1rem; padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
  }
  h3 { font-size: 0.9rem; color: var(--text-dim); margin-bottom: 0.5rem; }
  .section-desc { font-size: 0.82rem; color: var(--text-dim); margin-bottom: 0.75rem; }
  table {
    width: 100%; border-collapse: collapse; font-size: 0.85rem;
    background: var(--surface); border-radius: 8px; overflow: hidden;
  }
  th, td { padding: 0.5rem 0.65rem; text-align: left; border-bottom: 1px solid var(--border); }
  th {
    background: var(--surface2); color: var(--accent); font-weight: 600;
    font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.03em;
  }
  td { font-variant-numeric: tabular-nums; }
  td:not(:first-child):not(.weight-cell) { text-align: center; }
  .rank-cell { text-align: center; color: var(--text-dim); width: 2rem; }
  .weight-cell { text-align: center; color: var(--text-dim); font-size: 0.8rem; }
  .model-name { font-weight: 500; text-align: left !important; white-space: nowrap; }
  .model-col-header { white-space: nowrap; font-size: 0.75rem; }
  .score-high { color: var(--green); font-weight: 600; }
  .score-mid { color: var(--yellow); }
  .score-low { color: var(--red); }
  .na { color: var(--text-dim); }
  /* Category heatmap */
  .hm-cell {
    width: 60px; min-width: 60px; max-width: 80px; height: 28px;
    padding: 4px 6px; cursor: default; border: 1px solid var(--bg);
    font-size: 0.78rem; text-align: center; font-weight: 600;
  }
  .hm-high { background: rgba(34,197,94,0.25); color: var(--green); }
  .hm-mid  { background: rgba(234,179,8,0.25); color: var(--yellow); }
  .hm-low  { background: rgba(239,68,68,0.25); color: var(--red); }
  .hm-na   { background: var(--surface2); color: var(--text-dim); }
  .category-heatmap tr:hover td { opacity: 0.85; }
  .category-heatmap tr:hover td.model-name { color: var(--accent); }
  /* Legend */
  .legend { display: flex; gap: 1.2rem; font-size: 0.78rem; color: var(--text-dim); }
  .legend-item { display: flex; align-items: center; gap: 0.3rem; }
  .legend-swatch { width: 12px; height: 12px; border-radius: 2px; }
  /* Charts grid */
  .charts { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin: 1.5rem 0; }
  .radar-grid { grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); }
  .chart-box {
    background: var(--surface); border-radius: 8px; padding: 1rem;
    border: 1px solid var(--border);
  }
  canvas { width: 100% !important; display: block; }
  .heatmap-wrapper { overflow-x: auto; }
  /* Model detail cards */
  .model-card {
    background: var(--surface); border-radius: 8px; margin-bottom: 0.5rem;
    border: 1px solid var(--border);
  }
  .model-card summary {
    padding: 0.65rem 1rem; cursor: pointer; font-size: 0.85rem;
    display: flex; align-items: center; gap: 0.75rem; list-style: none;
  }
  .model-card summary::-webkit-details-marker { display: none; }
  .model-card summary::before { content: '▶'; font-size: 0.7rem; color: var(--text-dim); }
  .model-card[open] summary::before { content: '▼'; }
  .model-card summary:hover { background: var(--surface2); border-radius: 8px; }
  .model-card[open] summary { border-bottom: 1px solid var(--border); border-radius: 8px 8px 0 0; }
  .card-body { padding: 1rem; font-size: 0.85rem; }
  .runtime-label { color: var(--text-dim); margin-left: auto; font-size: 0.8rem; }
  .footer {
    margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid var(--border);
    color: var(--text-dim); font-size: 0.75rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem;
  }
  @media (max-width: 900px) { .charts { grid-template-columns: 1fr; } body { padding: 1rem; } }
</style>"""


# ── JavaScript (Canvas Charts) ─────────────────────────────────────────────


def _chart_js(models: list[RealworldModelData]) -> str:
    """Generate inline JS for radar charts."""
    # Build radar data JSON for each model
    radar_entries = []
    for i, m in enumerate(models):
        values = [m.by_category.get(cat, 0.0) for cat in ALL_CATEGORIES]
        radar_entries.append({
            "canvas_id": f"radar_{i}",
            "label": m.model[:30],
            "values": [round(v * 100, 1) for v in values],
            "color": COLORS[i % len(COLORS)],
        })

    axes_labels = [c.replace("_", " ").title() for c in ALL_CATEGORIES]
    radar_json = json.dumps({"axes": axes_labels, "models": radar_entries})
    radar_json = radar_json.replace("</", r"<\/")

    return f"""
const RADAR_DATA = {radar_json};

function drawRadar(canvasId, label, values, color) {{
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const axes = RADAR_DATA.axes;
  const n = axes.length;
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const H = 260;
  const rect = canvas.getBoundingClientRect();
  const W = rect.width || 280;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  ctx.scale(dpr, dpr);

  const cx = W / 2;
  const cy = H / 2 - 10;
  const r = Math.min(cx, cy) * 0.72;
  const step = (Math.PI * 2) / n;

  // Background rings
  for (let ring = 1; ring <= 4; ring++) {{
    const rr = (ring / 4) * r;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {{
      const angle = -Math.PI / 2 + i * step;
      const x = cx + rr * Math.cos(angle);
      const y = cy + rr * Math.sin(angle);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }}
    ctx.closePath();
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1;
    ctx.stroke();
    // Ring label
    ctx.fillStyle = 'rgba(255,255,255,0.25)';
    ctx.font = '9px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText((ring * 25) + '%', cx, cy - rr + 3);
  }}

  // Axis spokes
  for (let i = 0; i < n; i++) {{
    const angle = -Math.PI / 2 + i * step;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + r * Math.cos(angle), cy + r * Math.sin(angle));
    ctx.strokeStyle = 'rgba(255,255,255,0.12)';
    ctx.lineWidth = 1;
    ctx.stroke();
  }}

  // Axis labels
  ctx.fillStyle = '#8892b0';
  ctx.font = '10px sans-serif';
  for (let i = 0; i < n; i++) {{
    const angle = -Math.PI / 2 + i * step;
    const lx = cx + (r + 18) * Math.cos(angle);
    const ly = cy + (r + 18) * Math.sin(angle);
    ctx.textAlign = lx < cx - 5 ? 'right' : lx > cx + 5 ? 'left' : 'center';
    ctx.fillText(axes[i], lx, ly + 4);
  }}

  // Data polygon
  ctx.beginPath();
  for (let i = 0; i < n; i++) {{
    const angle = -Math.PI / 2 + i * step;
    const val = Math.max(0, Math.min(100, values[i] || 0));
    const dr = (val / 100) * r;
    const x = cx + dr * Math.cos(angle);
    const y = cy + dr * Math.sin(angle);
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }}
  ctx.closePath();
  ctx.fillStyle = color + '33';
  ctx.fill();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.stroke();

  // Data points
  for (let i = 0; i < n; i++) {{
    const angle = -Math.PI / 2 + i * step;
    const val = Math.max(0, Math.min(100, values[i] || 0));
    const dr = (val / 100) * r;
    ctx.beginPath();
    ctx.arc(cx + dr * Math.cos(angle), cy + dr * Math.sin(angle), 3.5, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }}
}}

// Draw all radar charts after layout is ready
window.addEventListener('load', function() {{
  RADAR_DATA.models.forEach(function(m) {{
    drawRadar(m.canvas_id, m.label, m.values, m.color);
  }});
}});
"""


# ── Main Entry Point ──────────────────────────────────────────────────────


def generate_realworld_report(
    output_path: Path | None = None,
    models: list[str] | None = None,
) -> Path:
    """Generate standalone HTML report for realworld benchmarks.

    Returns path to the generated HTML file.
    """
    model_data = load_realworld_data(models=models)
    timestamp = time.strftime("%Y-%m-%d %H:%M")

    # Determine output path
    out = output_path or (REPORTS_DIR / "realworld_report.html")
    out = Path(out)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        fallback = Path("/tmp/claude/loca-llama-reports")
        fallback.mkdir(parents=True, exist_ok=True)
        out = fallback / out.name

    # Build HTML
    if not model_data:
        content = _no_results_html(timestamp)
    else:
        content = _build_html(model_data, timestamp)

    out.write_text(content, encoding="utf-8")
    return out


def _no_results_html(timestamp: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Realworld Benchmark Report</title>
{_report_css()}
</head>
<body>
<div class="header">
  <h1>Realworld Benchmark Report</h1>
  <div class="meta">
    <span>Generated: {html.escape(timestamp)}</span>
  </div>
</div>
<div style="margin-top:3rem;text-align:center;color:var(--text-dim)">
  <p style="font-size:1.1rem">No realworld results found.</p>
  <p style="margin-top:0.5rem;font-size:0.85rem">
    Run the realworld benchmark first:
    <code>python -m loca_llama.realworld.runner &lt;model&gt;</code>
  </p>
</div>
<div class="footer">
  <span>Generated by Loca-LLAMA</span>
  <span>{html.escape(timestamp)}</span>
</div>
</body>
</html>"""


def _build_html(model_data: list[RealworldModelData], timestamp: str) -> str:
    hardware = model_data[0].hardware if model_data else ""

    sections = [
        _section_leaderboard(model_data),
        _section_heatmap(model_data),
        _section_radar(model_data),
        _section_contamination(model_data),
        _section_task_details(model_data),
    ]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Realworld Benchmark Report</title>
{_report_css()}
</head>
<body>

<div class="header">
  <h1>Realworld Benchmark Report</h1>
  <div class="meta">
    <span>Hardware: {html.escape(hardware or "unknown")}</span>
    <span>Models: {len(model_data)}</span>
    <span>Generated: {html.escape(timestamp)}</span>
  </div>
</div>

{''.join(sections)}

<div class="footer">
  <span>Generated by Loca-LLAMA</span>
  <span>Score colours: <span class="score-high">&ge;80%</span> <span class="score-mid">50&ndash;80%</span> <span class="score-low">&lt;50%</span></span>
</div>

<script>
{_chart_js(model_data)}
</script>
</body>
</html>"""
