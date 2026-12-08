"""What runs on the GPU: one EngineSpec per serving engine (vLLM and SGLang), same base model, same three adapters.

The backend's Modal code never hard-codes an engine. It asks the spec for the image, the command, the port, how to
pick an adapter, and how to read the start-up log. Every value was tested on a T4 in the spike of 8 Dec 2026:

    vLLM 0.33.0     ready 5:45 the first time (adapter downloads), base 57 tok/s, adapters 26 tok/s, TTFT ~0.45 s
    SGLang 0.5.23   ready 3:18, ~22–25 tok/s (no CUDA graphs on a T4), TTFT ~0.9 s, identical accuracy
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WATCHDOG_LOCAL = ROOT / "engine" / "watchdog.py"
WATCHDOG_REMOTE = "/app/watchdog.py"
CACHE_MOUNT = "/cache"

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TXN_REPO = "TARizvi/bank-txn-parser-qwen2.5-1.5b"     # its LoRA sits in the repo's adapter/ subfolder
TXN_LOCAL = f"{CACHE_MOUNT}/adapters/txn"
ADAPTERS = {
    "txn": f"{TXN_LOCAL}/adapter",                       # bank SMS → 9-field JSON (rank 16)
    "news": "9mark9/fin-lora-news-qwen2.5-1.5b",         # headline → Bearish / Bullish / Neutral (rank 16)
    "news_adv": "9mark9/fin-lora-news-qwen2.5-1.5b-adv", # the same, trained against planted sentences (rank 16)
}
ADAPTER_INFO = {
    "txn": {"repo": TXN_REPO, "job": "Bank SMS or statement line → JSON with 9 fields"},
    "news": {"repo": ADAPTERS["news"], "job": "Financial headline → Bearish / Bullish / Neutral"},
    "news_adv": {"repo": ADAPTERS["news_adv"], "job": "The same classifier, hardened against planted sentences"},
}

# The txn adapter cannot be loaded by repo name (it is in a subfolder), so the container downloads it to the cache
# volume before the engine starts. huggingface_hub ships with both engines.
PREFETCH = ("python -c \"from huggingface_hub import snapshot_download as s; "
            f"s('{TXN_REPO}', allow_patterns=['adapter/*'], local_dir='{TXN_LOCAL}')\" "
            "&& echo '[prefetch] txn adapter ready'")


@dataclass(frozen=True)
class Phase:
    """One start-up milestone, recognised by a regex on a log line. `detail` is filled from the named groups."""
    key: str
    label: str
    pattern: str
    detail: str = ""

    def match(self, line: str) -> str | None:
        m = re.search(self.pattern, line)
        if not m:
            return None
        return self.detail.format(**m.groupdict()) if self.detail else ""


@dataclass(frozen=True)
class EngineSpec:
    key: str                       # "vllm" | "sglang"
    label: str
    port: int
    served_name: str               # the `model` value for the base model
    adapter_mode: str              # "model": model=<adapter> (vLLM) · "lora_path": extra_body lora_path (SGLang)
    image_kind: str                # "slim" | "cuda-devel"
    packages: tuple[str, ...]
    server_args: tuple[str, ...]   # the engine command, without the API key
    api_key_flag: str
    phases: tuple[Phase, ...]
    harmless: tuple[str, ...]
    needs_warmup_probe: bool       # SGLang answers /v1/models ~2 min before it can serve: probe with 1 token
    env: dict[str, str] = field(default_factory=dict)
    gpu: str = "T4"
    base_model: str = BASE_MODEL
    adapters: dict[str, str] = field(default_factory=lambda: dict(ADAPTERS))

    def command(self, api_key: str, idle_minutes: float) -> list[str]:
        """The Sandbox command: fetch the txn adapter, then the watchdog (stop layer 2), which runs the engine."""
        watch = ["python", WATCHDOG_REMOTE, "--idle-minutes", str(idle_minutes), "--port", str(self.port), "--",
                 *self.server_args, f"{self.api_key_flag}={api_key}"]   # one token: a key may start with "-"
        return ["bash", "-c", f"{PREFETCH} && exec {shlex.join(watch)}"]

    def image(self):
        import modal   # imported here so the pure parts work without Modal installed
        if self.image_kind == "cuda-devel":
            # SGLang's flashinfer compiles attention kernels at start-up: it needs nvcc (spike finding)
            img = (modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
                   .apt_install("libnuma1", "build-essential"))
        else:
            img = modal.Image.debian_slim(python_version="3.12")
        return (img.uv_pip_install(*self.packages).env(self.env)
                .add_local_file(WATCHDOG_LOCAL, WATCHDOG_REMOTE, copy=True))

    def select(self, model: str | None) -> dict:
        """Request kwargs that choose the base model (None) or an adapter. SGLang ignores model=<adapter>
        silently and answers with the base model, so it gets lora_path instead (spike S2)."""
        if not model or model == "base":
            return {"model": self.served_name}
        if self.adapter_mode == "model":
            return {"model": model}
        return {"model": self.served_name, "extra_body": {"lora_path": model}}

    def is_harmless(self, line: str) -> bool:
        return any(re.search(p, line) for p in self.harmless)


_ENV = {"HF_HOME": f"{CACHE_MOUNT}/hf", "VLLM_CACHE_ROOT": f"{CACHE_MOUNT}/vllm", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
_PREFETCH_PHASE = Phase("prefetch", "Fetching the txn adapter", r"\[prefetch\] txn adapter ready")
_COMMON_HARMLESS = (r"unauthenticated requests to the HF Hub", r"HF_TOKEN")

VLLM = EngineSpec(
    key="vllm", label="vLLM 0.33.0", port=8000, served_name="qwen25", adapter_mode="model", image_kind="slim",
    packages=("vllm==0.33.0",),
    server_args=(
        "vllm", "serve", BASE_MODEL, "--served-model-name", "qwen25", "--host", "0.0.0.0", "--port", "8000",
        "--dtype", "half",                                  # T4: no bfloat16
        "--gpu-memory-utilization", "0.6", "--max-model-len", "4096", "--max-cudagraph-capture-size", "64",
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
        "--enable-prompt-tokens-details",
        "--enable-lora", "--max-lora-rank", "16", "--max-loras", "3", "--max-cpu-loras", "3",
        "--lora-modules", *[f"{k}={v}" for k, v in ADAPTERS.items()],
    ),
    api_key_flag="--api-key", env=_ENV, needs_warmup_probe=False,
    phases=(
        _PREFETCH_PHASE,
        Phase("engine", "Starting vLLM", r"\[watchdog [\d:]+\] starting engine"),
        Phase("weights", "Model weights loaded", r"Model loading took (?P<gib>[\d.]+) GiB", "{gib} GiB"),
        Phase("compile", "Compiling the model", r"Compiling a graph|Using cache directory: .*torch_compile_cache"),
        Phase("graphs", "Capturing CUDA graphs", r"Capturing CUDA graphs"),
        Phase("memory", "Memory plan", r"GPU KV cache size: (?P<tokens>[\d,]+) tokens", "KV cache {tokens} tokens"),
        Phase("adapters", "Loading LoRA adapters", r"Loaded new LoRA adapter: name '(?P<name>\w+)'", "{name}"),
        Phase("api", "API server up", r"Application startup complete"),
    ),
    harmless=_COMMON_HARMLESS + (
        r"Cannot use FA version 2", r"Casting torch\.bfloat16 to torch\.float16",
        r"Attempted to load weight .*bfloat16 into parameter with dtype torch\.float16",
        r"Using default LoRA kernel configs", r"different tokenizers for different LoRAs",
        r"Triton kernel JIT compilation during inference",
    ),
)

SGLANG = EngineSpec(
    key="sglang", label="SGLang 0.5.23", port=30000, served_name=BASE_MODEL, adapter_mode="lora_path",
    image_kind="cuda-devel", packages=("sglang==0.5.23",),
    server_args=(
        "python", "-m", "sglang.launch_server", "--model-path", BASE_MODEL, "--host", "0.0.0.0", "--port", "30000",
        "--mem-fraction-static", "0.6", "--chunked-prefill-size", "2048", "--context-length", "4096",
        "--enable-cache-report", "--enable-metrics", "--tool-call-parser", "qwen25",
        "--enable-lora", "--max-lora-rank", "16", "--max-loras-per-batch", "4",   # 3 adapters + the base model
        "--lora-paths", *[f"{k}={v}" for k, v in ADAPTERS.items()],
        "--attention-backend", "flashinfer", "--sampling-backend", "pytorch",
        "--disable-cuda-graph",                             # T4: about 2 minutes faster to start, slower to decode
    ),
    api_key_flag="--api-key", env=_ENV, needs_warmup_probe=True,
    phases=(
        _PREFETCH_PHASE,
        Phase("engine", "Starting SGLang", r"\[watchdog [\d:]+\] starting engine"),
        Phase("weights", "Model weights loaded", r"Load weight end\..*mem usage=(?P<gib>[\d.]+) GB", "{gib} GB"),
        Phase("adapters", "Loading LoRA adapters", r"Found local HF snapshot for 9mark9/(?P<name>[\w.-]+)", "{name}"),
        Phase("memory", "Memory plan", r"KV Cache is allocated.*#tokens: (?P<tokens>\d+)", "KV cache {tokens} tokens"),
        Phase("api", "API server up", r"Uvicorn running on"),
        Phase("warmup", "Compiling LoRA kernels (warm-up)", r"LoRA (shrink|expand) \(K="),
        Phase("fired", "Warm-up finished", r"fired up and ready to roll"),
    ),
    harmless=_COMMON_HARMLESS + (
        r"FastAPIDeprecationWarning", r"ORJSONResponse is deprecated", r"warnings\.warn\(",
        r"'sglang serve' is the recommended entrypoint", r"no tuned config, using defaults",
        r"Serving-time compilation can stall the engine",
    ),
)

SPECS = {VLLM.key: VLLM, SGLANG.key: SGLANG}
