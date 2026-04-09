"""FastAPI application factory for Loca-LLAMA web API."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, Request, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from loca_llama import __version__
from loca_llama.api.dependencies import init_state
from loca_llama.api.routes import all_routers
from loca_llama.api.state import AppState

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent.parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application lifecycle — start/stop MemoryMonitor."""
    state: AppState = app.state.app_state
    # Load HuggingFace model cache on startup
    try:
        from loca_llama.models import load_hf_models
        count = load_hf_models()
        if count:
            logger.info("Loaded %d HuggingFace models from cache", count)
    except Exception as exc:
        logger.warning("Failed to load HF models cache: %s", exc)
    logger.info("Starting MemoryMonitor (interval=%.1fs)", state.memory_monitor.interval)
    state.memory_monitor.start()
    try:
        yield
    finally:
        logger.info("Cancelling running jobs")
        for jobs in (
            state.benchmark_jobs,
            state.sweep_jobs,
            state.throughput_jobs,
            state.compare_jobs,
            state.sql_bench_jobs,
        ):
            for job in jobs.values():
                if job.task and not job.task.done():
                    job.task.cancel()
        logger.info("Stopping MemoryMonitor")
        await asyncio.to_thread(state.memory_monitor.stop)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Loca-LLAMA",
        description="Local LLM Apple Mac Analyzer — Web API",
        version=__version__,
        lifespan=lifespan,
    )

    # Restrict incoming Host headers to localhost only
    application.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["localhost", "127.0.0.1"],
    )

    # Restrict cross-origin requests to localhost only
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:8642", "http://localhost:8642", "http://127.0.0.1:8000", "http://localhost:8000"],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    # Add security response headers
    @application.middleware("http")
    async def add_security_headers(request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'unsafe-inline'; "
            "connect-src 'self'; "
            "img-src 'self' data:; "
            "font-src 'self'; "
            "frame-ancestors 'none'"
        )
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        return response

    # Create shared state and wire up dependency injection
    state = AppState()
    application.state.app_state = state
    init_state(state)

    # Register all API route groups under /api
    for router in all_routers:
        application.include_router(router, prefix="/api")

    # Mount static files last so /api routes take priority
    if STATIC_DIR.is_dir():
        application.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    return application


# Module-level app for `uvicorn loca_llama.api.app:app`
app = create_app()


def serve() -> None:
    """CLI entry point for `loca-llama-web`."""
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="loca-llama web dashboard")
    parser.add_argument("--port", type=int, default=8642, help="Port (default: 8642)")
    parser.add_argument("--host", default="127.0.0.1", help="Host (default: 127.0.0.1)")
    args = parser.parse_args()

    uvicorn.run(
        "loca_llama.api.app:app",
        host=args.host,
        port=args.port,
        reload=False,
        log_level="info",
    )
