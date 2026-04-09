"""Export endpoints — generate downloadable reports from benchmark results."""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from loca_llama.benchmark_results import load_results, detect_hardware_string

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/export", tags=["export"])


class ExportRequest(BaseModel):
    models: list[str] | None = None
    title: str | None = None
    type: str | None = None
    model: str | None = None


@router.post("/html", response_class=HTMLResponse)
async def export_html(req: ExportRequest) -> HTMLResponse:
    """Generate unified HTML report."""
    try:
        from loca_llama.unified_report import load_scorecards, generate_unified_report
        cards = await asyncio.to_thread(load_scorecards, models=req.models)
        if not cards:
            raise HTTPException(status_code=404, detail="No benchmark data found")
        metadata = {
            "title": req.title or "loca-llama Benchmark Report",
            "hardware": detect_hardware_string(),
            "generated": time.strftime("%Y-%m-%d %H:%M"),
        }
        html = await asyncio.to_thread(generate_unified_report, cards, metadata)
        return HTMLResponse(content=html)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("HTML export failed: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/json")
async def export_json(req: ExportRequest) -> dict[str, Any]:
    """Export raw results as JSON."""
    try:
        records = await asyncio.to_thread(
            load_results, type_filter=req.type, model_filter=req.model, limit=500
        )
        results = []
        for rec in records:
            results.append({
                "filename": rec.filename,
                "type": rec.type,
                "model": rec.model,
                "runtime": rec.runtime,
                "hardware": rec.hardware or detect_hardware_string(),
                "timestamp": rec.timestamp,
                "tokens_per_second": round(rec.tokens_per_second, 2) if rec.tokens_per_second else None,
                "ttft_ms": round(rec.ttft_ms, 2) if rec.ttft_ms else None,
                "quality_scores": rec.quality_scores,
                "settings": rec.settings,
            })
        return {"results": results, "count": len(results)}
    except Exception as e:
        logger.error("JSON export failed: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/csv")
async def export_csv(req: ExportRequest) -> Response:
    """Export results as CSV download."""
    try:
        records = await asyncio.to_thread(
            load_results, type_filter=req.type, model_filter=req.model, limit=500
        )
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "model", "runtime", "type", "hardware", "timestamp",
            "tokens_per_second", "ttft_ms", "total_time_ms",
            "quality_pass_rate", "settings",
        ])
        for rec in records:
            pass_rate = ""
            if rec.quality_scores:
                pass_rate = str(rec.quality_scores.get("pass_rate", ""))
            writer.writerow([
                rec.model, rec.runtime, rec.type,
                rec.hardware or detect_hardware_string(),
                time.strftime("%Y-%m-%d %H:%M", time.localtime(rec.timestamp)),
                round(rec.tokens_per_second, 2) if rec.tokens_per_second else "",
                round(rec.ttft_ms, 2) if rec.ttft_ms else "",
                round(rec.total_time_ms, 2) if rec.total_time_ms else "",
                pass_rate,
                str(rec.settings) if rec.settings else "",
            ])
        csv_content = output.getvalue()
        return Response(
            content=csv_content,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=loca-llama-export.csv"},
        )
    except Exception as e:
        logger.error("CSV export failed: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/realworld", response_class=HTMLResponse)
async def export_realworld(req: ExportRequest) -> HTMLResponse:
    """Generate realworld benchmark HTML report."""
    try:
        from loca_llama.realworld.realworld_report import generate_realworld_report
        html = await asyncio.to_thread(generate_realworld_report)
        return HTMLResponse(content=html)
    except ImportError:
        raise HTTPException(status_code=501, detail="Realworld report module not available")
    except Exception as e:
        logger.error("Realworld export failed: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error")
