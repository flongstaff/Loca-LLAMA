"""Route aggregation — collects all APIRouters for registration."""

from __future__ import annotations

from .analysis import router as analysis_router
from .benchmark import router as benchmark_router
from .compare import router as compare_router
from .hardware import router as hardware_router
from .hub import router as hub_router
from .memory import router as memory_router
from .models import router as models_router
from .quantization import router as quantization_router
from .recommend import router as recommend_router
from .results import router as results_router
from .runtime import router as runtime_router
from .scanner import router as scanner_router
from .sql_bench_routes import router as sql_bench_router
from .sweep import router as sweep_router
from .templates import router as templates_router
from .throughput_routes import router as throughput_router
from .calculator import router as calculator_router
from .omlx import router as omlx_router
from .providers import router as providers_router
from .judge import router as judge_router
from .export import router as export_router
from .author import router as author_router
from .quality_routes import router as quality_router
from .eval_routes import router as standard_eval_router
from .realworld_routes import router as realworld_router

all_routers = [
    hardware_router,
    models_router,
    quantization_router,
    analysis_router,
    templates_router,
    scanner_router,
    hub_router,
    benchmark_router,
    sweep_router,
    throughput_router,
    compare_router,
    sql_bench_router,
    memory_router,
    runtime_router,
    calculator_router,
    recommend_router,
    results_router,
    omlx_router,
    providers_router,
    judge_router,
    export_router,
    author_router,
    quality_router,
    standard_eval_router,
    realworld_router,
]
