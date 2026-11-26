"""Centralized configuration for ScriptSense V3 (single-model architecture)."""
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
SELECTED_MODEL_DIR = MODELS_DIR / "selected_model"
UPLOADS_DIR = ROOT_DIR / "uploads"
EVAL_DIR = ROOT_DIR / "evaluation"
REFERENCE_SAMPLES_DIR = EVAL_DIR / "reference_samples"
RESULTS_DIR = EVAL_DIR / "results"
REPORTS_DIR = ROOT_DIR / "reports"

# Keep any library/PyTorch temporary caches strictly inside the project directory
TORCH_CACHE_DIR = MODELS_DIR / "torch_cache"
for _d in (MODELS_DIR, SELECTED_MODEL_DIR, UPLOADS_DIR, REFERENCE_SAMPLES_DIR, RESULTS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(MODELS_DIR))
os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODEL_NAME = "Qwen3-VL-2B-Instruct"
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"

# Processor pixel budget: preserves crisp handwriting without exceeding 6 GB VRAM
PROCESSOR_MIN_PIXELS = 256 * 28 * 28
PROCESSOR_MAX_PIXELS = 1280 * 28 * 28
MAX_NEW_TOKENS = 1024
MAX_IMAGE_DIM = 3200
PDF_RENDER_DPI = 200
MAX_PDF_PAGES = 25
MAX_LINES_PER_REGION = 8

MAX_UPLOAD_BYTES = 40 * 1024 * 1024  # 40 MB
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_EXTS = ALLOWED_IMAGE_EXTS | {".pdf"}

UNCERTAIN_CHAR_THRESHOLD = 0.70

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 5000
