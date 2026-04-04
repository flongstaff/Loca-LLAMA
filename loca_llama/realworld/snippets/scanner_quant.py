"""Scan for locally downloaded LLM models from LM Studio and llama.cpp."""

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LocalModel:
    """A model file found on disk."""

    name: str
    path: Path
    size_gb: float
    format: str  # "gguf", "mlx", "safetensors", "bin"
    source: str  # "lm-studio", "llama.cpp", "huggingface", "mlx-community", "custom"
    quant: str | None = None  # Detected quantization from filename
    family: str | None = None  # Detected model family
    repo_id: str | None = None  # HuggingFace repo id if detectable
    metadata: dict = field(default_factory=dict)


# Known LM Studio model directories (macOS)
LM_STUDIO_PATHS = [
    Path.home() / ".cache" / "lm-studio" / "models",
    Path.home() / ".lmstudio" / "models",
]

# Known llama.cpp model directory
LLAMA_CPP_PATHS = [
    Path.home() / "llama.cpp" / "models",
    Path.home() / ".local" / "share" / "llama.cpp" / "models",
]

# HuggingFace cache
HUGGINGFACE_PATHS = [
    Path.home() / ".cache" / "huggingface" / "hub",
]

# Quantization patterns in filenames
QUANT_PATTERN = re.compile(
    r"(Q[2-8]_[KS0](?:_[SML])?|F16|FP16|FP32|BF16|q4_0|q4_1|q5_0|q5_1|q8_0|IQ[1-4]_[A-Z]+)",
    re.IGNORECASE,
)

# Model family patterns
FAMILY_PATTERNS = {
    "Llama": re.compile(r"llama[-_]?3?\.?[0-9]*", re.IGNORECASE),
    "Mistral": re.compile(r"mistral", re.IGNORECASE),
    "Mixtral": re.compile(r"mixtral", re.IGNORECASE),
    "Phi": re.compile(r"phi[-_]?[234]", re.IGNORECASE),
    "Gemma": re.compile(r"gemma", re.IGNORECASE),
    "Qwen": re.compile(r"qwen", re.IGNORECASE),
    "DeepSeek": re.compile(r"deep[-_]?seek", re.IGNORECASE),
    "Command": re.compile(r"command[-_]?r", re.IGNORECASE),
    "CodeLlama": re.compile(r"code[-_]?llama", re.IGNORECASE),
    "Yi": re.compile(r"\byi[-_]", re.IGNORECASE),
    "StarCoder": re.compile(r"star[-_]?coder", re.IGNORECASE),
    "Falcon": re.compile(r"falcon", re.IGNORECASE),
}


def detect_quant(filename: str) -> str | None:
    """Extract quantization format from filename."""
    match = QUANT_PATTERN.search(filename)
    return match.group(1).upper() if match else None


def detect_family(name: str) -> str | None:
    """Detect model family from name or path."""
    for family, pattern in FAMILY_PATTERNS.items():
        if pattern.search(name):
            return family
    return None


def file_size_gb(path: Path) -> float:
    """Get file size in GB."""
    try:
        return path.stat().st_size / (1024**3)
    except OSError:
        return 0.0


def dir_size_gb(path: Path) -> float:
    """Get total size of a directory in GB."""
    total = 0
    try:
        for f in path.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
    except OSError:
        pass
    return total / (1024**3)


def scan_gguf_files(directory: Path, source: str) -> list[LocalModel]:
    """Scan a directory for GGUF model files."""
    models = []
    if not directory.exists():
        return models

    for gguf_file in directory.rglob("*.gguf"):
        name = gguf_file.stem
        size = file_size_gb(gguf_file)
        quant = detect_quant(name)
        family = detect_family(str(gguf_file))

        # Try to extract repo_id from path structure
        repo_id = None
        rel = None
        try:
            rel = gguf_file.relative_to(directory)
        except ValueError:
            pass
        if rel and len(rel.parts) >= 2:
            repo_id = f"{rel.parts[0]}/{rel.parts[1]}"

        models.append(LocalModel(
            name=name,
            path=gguf_file,
            size_gb=size,
            format="gguf",
            source=source,
            quant=quant,
            family=family,
            repo_id=repo_id,
        ))

    return models
