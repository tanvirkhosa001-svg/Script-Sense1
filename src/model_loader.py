"""Singleton model loader for the single winning recognition model (Qwen3-VL-2B-Instruct)."""
import gc
import time
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from config.settings import (
    MODEL_ID,
    MODEL_NAME,
    PROCESSOR_MAX_PIXELS,
    PROCESSOR_MIN_PIXELS,
    SELECTED_MODEL_DIR,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

_loaded: dict[str, object] = {}


def load_model():
    """Load the single selected pretrained model once and reuse across requests."""
    if "bundle" not in _loaded:
        t0 = time.perf_counter()
        has_local = (SELECTED_MODEL_DIR / "config.json").exists() and any(
            SELECTED_MODEL_DIR.glob("*.safetensors")
        )
        source = str(SELECTED_MODEL_DIR) if has_local else MODEL_ID
        proc = AutoProcessor.from_pretrained(
            source,
            size={"shortest_edge": PROCESSOR_MIN_PIXELS, "longest_edge": PROCESSOR_MAX_PIXELS},
            local_files_only=has_local,
        )
        mdl = Qwen3VLForConditionalGeneration.from_pretrained(
            source,
            torch_dtype=DTYPE,
            low_cpu_mem_usage=True,
            device_map={"": DEVICE},
            local_files_only=has_local,
        )
        mdl.eval()
        load_s = round(time.perf_counter() - t0, 3)
        _loaded["bundle"] = (proc, mdl, load_s)
    return _loaded["bundle"]


def unload_model():
    if "bundle" in _loaded:
        del _loaded["bundle"]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def get_model_status() -> dict:
    has_weights = (SELECTED_MODEL_DIR / "config.json").exists() and any(
        SELECTED_MODEL_DIR.glob("*.safetensors")
    )
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    vram_mb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    bundle = _loaded.get("bundle")
    return {
        "model_name": MODEL_NAME,
        "model_id": MODEL_ID,
        "model_ready": has_weights,
        "loaded_in_memory": bundle is not None,
        "load_time_s": bundle[2] if bundle is not None else None,
        "device": DEVICE,
        "dtype": str(DTYPE).replace("torch.", ""),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "vram_total_mb": vram_mb,
    }
