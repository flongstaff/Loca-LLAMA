"""Apple Silicon hardware specifications database."""

import logging
import os
import platform
import re
import subprocess
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MacSpec:
    chip: str
    cpu_cores: int
    gpu_cores: int
    neural_engine_cores: int
    memory_gb: int
    memory_bandwidth_gbs: float  # GB/s
    gpu_tflops: float

    @property
    def usable_memory_gb(self) -> float:
        """Memory available for LLM after OS/app overhead (~3-4 GB)."""
        return self.memory_gb - 4.0


# Pre-defined Apple Silicon configurations
APPLE_SILICON_SPECS: dict[str, MacSpec] = {
    # M1 family
    "M1 8GB": MacSpec("M1", 8, 8, 16, 8, 68.25, 2.6),
    "M1 16GB": MacSpec("M1", 8, 8, 16, 16, 68.25, 2.6),
    "M1 Pro 16GB": MacSpec("M1 Pro", 10, 16, 16, 16, 200.0, 5.2),
    "M1 Pro 32GB": MacSpec("M1 Pro", 10, 16, 16, 32, 200.0, 5.2),
    "M1 Max 32GB": MacSpec("M1 Max", 10, 32, 16, 32, 400.0, 10.4),
    "M1 Max 64GB": MacSpec("M1 Max", 10, 32, 16, 64, 400.0, 10.4),
    "M1 Ultra 64GB": MacSpec("M1 Ultra", 20, 64, 32, 64, 800.0, 20.8),
    "M1 Ultra 128GB": MacSpec("M1 Ultra", 20, 64, 32, 128, 800.0, 20.8),
    # M2 family
    "M2 8GB": MacSpec("M2", 8, 10, 16, 8, 100.0, 3.6),
    "M2 16GB": MacSpec("M2", 8, 10, 16, 16, 100.0, 3.6),
    "M2 24GB": MacSpec("M2", 8, 10, 16, 24, 100.0, 3.6),
    "M2 Pro 16GB": MacSpec("M2 Pro", 12, 19, 16, 16, 200.0, 6.8),
    "M2 Pro 32GB": MacSpec("M2 Pro", 12, 19, 16, 32, 200.0, 6.8),
    "M2 Max 32GB": MacSpec("M2 Max", 12, 38, 16, 32, 400.0, 13.6),
    "M2 Max 64GB": MacSpec("M2 Max", 12, 38, 16, 64, 400.0, 13.6),
    "M2 Max 96GB": MacSpec("M2 Max", 12, 38, 16, 96, 400.0, 13.6),
    "M2 Ultra 64GB": MacSpec("M2 Ultra", 24, 76, 32, 64, 800.0, 27.2),
    "M2 Ultra 128GB": MacSpec("M2 Ultra", 24, 76, 32, 128, 800.0, 27.2),
    "M2 Ultra 192GB": MacSpec("M2 Ultra", 24, 76, 32, 192, 800.0, 27.2),
    # M3 family
    "M3 8GB": MacSpec("M3", 8, 10, 16, 8, 100.0, 4.1),
    "M3 16GB": MacSpec("M3", 8, 10, 16, 16, 100.0, 4.1),
    "M3 24GB": MacSpec("M3", 8, 10, 16, 24, 100.0, 4.1),
    "M3 Pro 18GB": MacSpec("M3 Pro", 12, 18, 16, 18, 150.0, 7.4),
    "M3 Pro 36GB": MacSpec("M3 Pro", 12, 18, 16, 36, 150.0, 7.4),
    "M3 Max 36GB": MacSpec("M3 Max", 16, 40, 16, 36, 400.0, 16.4),
    "M3 Max 48GB": MacSpec("M3 Max", 16, 40, 16, 48, 400.0, 16.4),
    "M3 Max 64GB": MacSpec("M3 Max", 16, 40, 16, 64, 400.0, 16.4),
    "M3 Max 96GB": MacSpec("M3 Max", 14, 30, 16, 96, 300.0, 12.3),
    "M3 Max 128GB": MacSpec("M3 Max", 16, 40, 16, 128, 400.0, 16.4),
    "M3 Ultra 64GB": MacSpec("M3 Ultra", 32, 80, 32, 64, 800.0, 32.8),
    "M3 Ultra 128GB": MacSpec("M3 Ultra", 32, 80, 32, 128, 800.0, 32.8),
    "M3 Ultra 192GB": MacSpec("M3 Ultra", 32, 80, 32, 192, 800.0, 32.8),
    # M4 family
    "M4 16GB": MacSpec("M4", 10, 10, 16, 16, 120.0, 4.6),
    "M4 24GB": MacSpec("M4", 10, 10, 16, 24, 120.0, 4.6),
    "M4 32GB": MacSpec("M4", 10, 10, 16, 32, 120.0, 4.6),
    "M4 Pro 24GB": MacSpec("M4 Pro", 12, 16, 16, 24, 273.0, 7.5),
    "M4 Pro 48GB": MacSpec("M4 Pro", 12, 16, 16, 48, 273.0, 7.5),
    "M4 Pro 24GB (14C)": MacSpec("M4 Pro", 14, 20, 16, 24, 273.0, 9.4),
    "M4 Pro 48GB (14C)": MacSpec("M4 Pro", 14, 20, 16, 48, 273.0, 9.4),
    "M4 Max 36GB": MacSpec("M4 Max", 16, 40, 16, 36, 546.0, 18.7),
    "M4 Max 48GB": MacSpec("M4 Max", 16, 40, 16, 48, 546.0, 18.7),
    "M4 Max 64GB": MacSpec("M4 Max", 16, 40, 16, 64, 546.0, 18.7),
    "M4 Max 128GB": MacSpec("M4 Max", 16, 40, 16, 128, 546.0, 18.7),
    "M4 Ultra 128GB": MacSpec("M4 Ultra", 32, 80, 32, 128, 819.2, 37.4),
    "M4 Ultra 192GB": MacSpec("M4 Ultra", 32, 80, 32, 192, 819.2, 37.4),
    "M4 Ultra 256GB": MacSpec("M4 Ultra", 32, 80, 32, 256, 819.2, 37.4),
}


def _sysctl(key: str) -> str:
    """Read a sysctl value, returning empty string on failure."""
    try:
        return subprocess.run(
            ["sysctl", "-n", key],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError, ValueError, TimeoutError) as e:
        logger.debug("sysctl %s failed: %s", key, e)
        return ""


def _detect_via_system_profiler() -> tuple[str, int, int] | None:
    """Fallback detection using system_profiler when sysctl is unavailable.

    Returns (chip_name, memory_gb, cpu_cores) or None.
    """
    try:
        result = subprocess.run(
            ["system_profiler", "SPHardwareDataType"],
            capture_output=True, text=True, timeout=10,
        )
        text = result.stdout
        if not text:
            return None

        # Extract chip name: "Chip: Apple M4 Pro"
        chip_match = re.search(r"Chip:\s*Apple\s+(.+)", text)
        if not chip_match:
            return None
        chip_name = chip_match.group(1).strip()

        # Extract memory: "Memory: 48 GB"
        mem_match = re.search(r"Memory:\s*(\d+)\s*GB", text)
        mem_gb = int(mem_match.group(1)) if mem_match else 0

        # Extract CPU cores: "Total Number of Cores: 12 (10 performance and 2 efficiency)"
        cores_match = re.search(r"Total Number of Cores:\s*(\d+)", text)
        cpu_cores = int(cores_match.group(1)) if cores_match else 0

        if not mem_gb:
            # Try os.sysconf as last resort for memory
            try:
                pages = os.sysconf("SC_PHYS_PAGES")
                page_size = os.sysconf("SC_PAGE_SIZE")
                mem_gb = round(pages * page_size / (1024 ** 3))
            except (ValueError, OSError):
                pass

        if mem_gb:
            return chip_name, mem_gb, cpu_cores
        return None
    except (subprocess.SubprocessError, OSError, TimeoutError) as e:
        logger.debug("system_profiler fallback failed: %s", e)
        return None


def detect_mac() -> tuple[str, MacSpec] | None:
    """Auto-detect current Mac's Apple Silicon chip and memory.

    Tries sysctl first (fast), falls back to system_profiler if sysctl
    is blocked by sandbox or unavailable.

    Returns (key, MacSpec) matching APPLE_SILICON_SPECS, or None.
    """
    # Fast path: sysctl
    brand = _sysctl("machdep.cpu.brand_string")  # e.g. "Apple M4 Pro"
    if brand.startswith("Apple "):
        chip_name = brand.removeprefix("Apple ")
        mem_raw = _sysctl("hw.memsize")
        mem_gb = round(int(mem_raw) / (1024 ** 3)) if mem_raw else 0
        cpu_cores_raw = _sysctl("hw.physicalcpu")
        cpu_cores = int(cpu_cores_raw) if cpu_cores_raw else 0
    else:
        # Fallback: system_profiler (works when sysctl is sandboxed)
        logger.info("sysctl failed, trying system_profiler fallback")
        fallback = _detect_via_system_profiler()
        if fallback is None:
            # Last resort: check platform to confirm we're on Apple Silicon
            if platform.machine() != "arm64":
                return None
            logger.warning("All detection methods failed on arm64 machine")
            return None
        chip_name, mem_gb, cpu_cores = fallback

    if not mem_gb:
        return None

    # Try exact match first (standard key format)
    key = f"{chip_name} {mem_gb}GB"
    if key in APPLE_SILICON_SPECS:
        # Verify CPU core count matches — catches variant SKUs like M4 Pro 14C
        spec = APPLE_SILICON_SPECS[key]
        if spec.cpu_cores == cpu_cores:
            return key, spec

    # Try variant key with core-count suffix (e.g. "M4 Pro 48GB (14C)")
    variant_key = f"{chip_name} {mem_gb}GB ({cpu_cores}C)"
    if variant_key in APPLE_SILICON_SPECS:
        return variant_key, APPLE_SILICON_SPECS[variant_key]

    # Fallback: return standard key even if core count doesn't match exactly
    if key in APPLE_SILICON_SPECS:
        return key, APPLE_SILICON_SPECS[key]

    return None
