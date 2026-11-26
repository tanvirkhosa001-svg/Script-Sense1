# ScriptSense — Project Cleanup Report

## 1. Initial Project Structure
Before cleanup (following V3 consolidation and pre-cleanup audit), `e:\scriptsense` (`9,031,916,257` bytes / `8.412 GB`) contained:
- Core application & modules (`app.py`, `config/settings.py`, `src/*.py`, `static/{index.html,style.css,script.js}`)
- Winning model files (`models/selected_model/` — 10 files, `4,068.99 MB`)
- Empty cache directory (`models/torch_cache/`, `0 B`)
- Python bytecode cache directories (`__pycache__/`, `config/__pycache__/`, `src/__pycache__/`, `evaluation/__pycache__/`, `83,006 B`)
- Virtual environment (`venv/`, `4,543.75 MB`) including unused `protobuf 7.36.2`
- Evaluation & reports (`evaluation/`, `tests/`, `reports/`, `uploads/.gitkeep`)

*(Note: During the earlier V3 model-consolidation stage inside `e:\scriptsense`, `models/hf_cache/` (`11,095.33 MB`), `data/` (`2,287.89 MB`), `models/*.pt` (`13.81 MB`), and unused packages `rapidocr-onnxruntime`, `onnxruntime`, `pyclipper`, `shapely`, and `sentencepiece` were already removed after `Qwen/Qwen3-VL-2B-Instruct` won the 12-category comparison.)*

---

## 2. Files Removed
Staged into `_cleanup_quarantine/` with `manifest.json`, verified via post-quarantine tests, and then permanently deleted:

| Item | Original Location | Size | Reason Removed |
|---|---|---:|---|
| Root bytecode cache | `__pycache__/` (`app.cpython-312.pyc`) | 6,714 B | Auto-generated `.pyc` bytecode cache |
| Config bytecode cache | `config/__pycache__/` (`__init__.pyc`, `settings.pyc`) | 2,003 B | Auto-generated `.pyc` bytecode cache |
| Source bytecode cache | `src/__pycache__/` (6 `.pyc` files) | 60,841 B | Auto-generated `.pyc` bytecode cache |
| Evaluation bytecode cache | `evaluation/__pycache__/` (`benchmark_suite.pyc`) | 13,448 B | Auto-generated `.pyc` bytecode cache |
| Empty PyTorch cache dir | `models/torch_cache/` | 0 B | Unused empty folder pre-created by `config/settings.py` |
| Unused pip package | `protobuf 7.36.2` (in `venv/` & `requirements.txt`) | ~2.62 MB | Only used by rejected TrOCR-small SentencePiece; unreferenced in AST or runtime `sys.modules` |

---

## 3. Files Retained
Every retained file was verified as actively required or protected user/benchmark data:
- **Application & Config**: `app.py`, `config/__init__.py`, `config/settings.py`, `README.md`, `requirements.txt`, `.gitignore`.
- **Single-Model Pipeline (`src/`)**: `src/model_loader.py`, `src/recognizer.py`, `src/image_processor.py`, `src/document_processor.py`, `src/accuracy_evaluator.py`, `src/__init__.py`.
- **Frontend (`static/`)**: `static/index.html`, `static/style.css`, `static/script.js`.
- **Winning Model (`models/selected_model/`)**: All 10 files (`model.safetensors`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `chat_template.json`, `preprocessor_config.json`, `video_preprocessor_config.json`).
- **Tests (`tests/`)**: `tests/test_recognition.py`, `tests/test_upload.py`, `tests/test_full_page.py`, `tests/test_api.py`, `tests/__init__.py`.
- **Evaluation & User Samples (`evaluation/`)**: `evaluation/benchmark.py`, `evaluation/benchmark_suite.py`, `evaluation/results/uniform_model_comparison.json`, `evaluation/results/v3_final_benchmark.json`, and user-submitted sample `evaluation/reference_samples/sample_20261126_141424_2411.{json,_p1.png}`.
- **Reports & Inventory**: `CLEANUP_INVENTORY.md`, `reports/MODEL_SELECTION_REPORT.md`, `reports/SCRIPTSENSE_FINAL_REPORT.md`, `PROJECT_CLEANUP_REPORT.md`.
- **Runtime Placeholder**: `uploads/.gitkeep` (`0 B`).
- **Virtual Environment**: `venv/` (`4,541.13 MB` — Python 3.12 + CUDA PyTorch `2.14.1+cu126`).

---

## 4. Files Relocated
- During this cleanup pass, unnecessary items were temporarily relocated into `_cleanup_quarantine/` (recorded in `_cleanup_quarantine/manifest.json`) while running post-quarantine validation, and permanently deleted after all tests passed.
- No active source files or model files required relocation during this pass because the V3 directory structure (`config/`, `src/`, `static/`, `models/selected_model/`, `tests/`, `evaluation/`, `reports/`) was already organized.
- Two minimal safety optimizations were applied in place:
  - `config/settings.py`: stopped auto-creating empty `models/torch_cache/` on import.
  - `src/model_loader.py`: added `low_cpu_mem_usage=True, device_map={"": DEVICE}` so `Qwen3-VL-2B-Instruct` loads directly onto the target device with lower Windows pagefile commit memory.

---

## 5. Dependency Changes
AST static import analysis and runtime `sys.modules` inspection confirmed all active third-party dependencies:
- **Removed**: `protobuf` (7.36.2) — uninstalled from `venv` and removed from `requirements.txt`.
- **Retained in `requirements.txt`**:
  - `torch` (`2.14.1+cu126`) & `torchvision` (`0.29.2`, dynamically imported by `Qwen3VLProcessor`)
  - `transformers` (`5.24.1`), `accelerate` (`1.16.0`, required for `low_cpu_mem_usage` & `device_map`), `psutil` (`7.2.2`, used by `accelerate`)
  - `flask` (`3.1.3`), `opencv-python` (`5.1.0.95`), `numpy` (`2.5.5`), `pillow` (`13.0.0`), `pypdfium2` (`5.15.2`)

---

## 6. Model Cleanup
- **Retained Winning Model**: `Qwen/Qwen3-VL-2B-Instruct` inside `models/selected_model/` (`4,068.99 MB`, SHA-256 of `model.safetensors`: `7de1838c87a5349b...`).
- **Previously Removed Unselected Models (V3 Consolidation)**: `models/hf_cache/` (`11,095.33 MB`: `trocr-small-handwritten`, `trocr-large-handwritten`, duplicate HF cache blobs), `data/` (`2,287.89 MB`: MNIST/EMNIST raw datasets), `models/*.pt` (`13.81 MB`: MNIST/EMNIST CNN checkpoints), and `rapidocr-onnxruntime` (`~15 MB`).
- **Removed in This Cleanup Pass**: Empty `models/torch_cache/` (`0 B`).

---

## 7. Storage Comparison

### A. Current Cleanup Pass (V3 Pre-Cleanup vs Post-Cleanup)
| Category | Before cleanup | After cleanup |
|---|---:|---:|
| Source code, tests, docs, static, eval scripts | 111.7 KB | 111.7 KB |
| Model weights (`models/selected_model/`) | 4,068.99 MB | 4,068.99 MB |
| Virtual environment (`venv/`) | 4,543.75 MB | 4,541.13 MB |
| Cache files (`__pycache__`, `torch_cache`) | 81.1 KB (`83,006 B`) | 0.0 KB (`0 B`) |
| Evaluation results & user reference samples | 599.7 KB | 599.7 KB |
| **Total project size** | **8.412 GB (`9,031,916,257 B`)** | **8.409 GB (`9,029,091,432 B`)** |

*(Combined cumulative reduction from initial V2 multi-model state — `~11.1 GB` HF cache + `~2.29 GB` MNIST/EMNIST datasets + `~13.8 MB` CNN `.pt` + current pass — is **`~13.4 GB`** saved while preserving full accuracy.)*

---

## 8. Testing Results
All tests ran sequentially before quarantine and again after quarantine (with `PYTHONDONTWRITEBYTECODE=1`):

| Check | Pre-Cleanup | Post-Quarantine | Key Result |
|---|---|---|---|
| `tests/test_recognition.py` | PASS | PASS | Verbatim text, cursive (`CER=0.0`), OpenCV polylines (`"CAT 7"`), printed+symbols (`CER=0.0`), `[unclear]` scribble |
| `tests/test_upload.py` | PASS | PASS | `JPG`, `JPEG`, `PNG`, `WEBP`, `BMP` full-res decoding, EXIF orientation, 2-page PDF |
| `tests/test_full_page.py` | PASS | PASS | Perspective-warped ruled notebook (`CER=0.0`, `32.34s`), dense 16-line chunked page (`CER=0.0`, 16/16 lines) |
| `tests/test_api.py` | PASS | PASS | `/`, `/api/health`, JSON `POST /api/recognize`, `POST /api/eval_samples`, blank/corrupt/bad-ext `400` handling |
| Live Flask HTTP (`127.0.0.1:5055`) | PASS | PASS | `/api/health` (`200`), `/` (`200`), `/static/style.css` (`200`), `/static/script.js` (`200`) |

---

## 9. Final Folder Structure
```text
e:\scriptsense\
├── .gitignore
├── CLEANUP_INVENTORY.md
├── PROJECT_CLEANUP_REPORT.md
├── README.md
├── requirements.txt
├── app.py
├── config/
│   ├── __init__.py
│   └── settings.py
├── evaluation/
│   ├── benchmark.py
│   ├── benchmark_suite.py
│   ├── reference_samples/
│   │   ├── .gitkeep
│   │   ├── sample_20261126_141424_2411.json
│   │   └── sample_20261126_141424_2411_p1.png
│   └── results/
│       ├── uniform_model_comparison.json
│       └── v3_final_benchmark.json
├── models/
│   └── selected_model/
│       ├── chat_template.json
│       ├── config.json
│       ├── generation_config.json
│       ├── merges.txt
│       ├── model.safetensors
│       ├── preprocessor_config.json
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       ├── video_preprocessor_config.json
│       └── vocab.json
├── reports/
│   ├── MODEL_SELECTION_REPORT.md
│   └── SCRIPTSENSE_FINAL_REPORT.md
├── src/
│   ├── __init__.py
│   ├── accuracy_evaluator.py
│   ├── document_processor.py
│   ├── image_processor.py
│   ├── model_loader.py
│   └── recognizer.py
├── static/
│   ├── index.html
│   ├── script.js
│   └── style.css
├── tests/
│   ├── __init__.py
│   ├── test_api.py
│   ├── test_full_page.py
│   ├── test_recognition.py
│   └── test_upload.py
├── uploads/
│   └── .gitkeep
└── venv/
```

---

## 10. Remaining Limitations
- `venv/` occupies `4,541.13 MB` primarily due to `torch 2.14.1+cu126` CUDA libraries (`4,045.33 MB`), which are required for RTX 3050 GPU inference and cannot be removed without falling back to slow CPU-only execution.
- Python will naturally recreate `__pycache__/` folders on normal runs (`python app.py`) unless invoked with `python -B` or `PYTHONDONTWRITEBYTECODE=1`.
- An external pre-existing `python.exe` process outside `e:\scriptsense` was observed listening on port `5000` during live HTTP testing, so live V3 verification ran on port `5055`; close any prior server before running `python app.py` on port `5000`.
