# ScriptSense — Cleanup Inventory

Generated prior to quarantine/deletion inside `e:\scriptsense`.

## 1. Pre-Cleanup Baseline State
- **Active Entry Point**: `app.py` (`Flask` on `127.0.0.1:5000`)
- **Active Selected Model**: `models/selected_model/` (`Qwen/Qwen3-VL-2B-Instruct`, `4,265,500,306 B` / `4,068.00 MB`)
- **Active Virtual Environment**: `venv/` (`4,543.75 MB`, Python 3.12, `torch 2.14.1+cu126`, CUDA RTX 3050 6GB)
- **User Personal Reference Sample**: `evaluation/reference_samples/sample_20261126_141424_2411.*` (MUST RETAIN)
- **Pre-Cleanup Tests**: `test_recognition.py`, `test_upload.py`, `test_full_page.py`, `test_api.py`, and live `/api/health` all **PASSED**.

### Important Checksums (`models/selected_model/`)
| File | Size (Bytes) | SHA-256 (Prefix) |
|---|---:|---|
| `model.safetensors` | 4,255,140,312 | `7de1838c87a5349b` |
| `tokenizer.json` | 7,032,403 | `a5d85b6dcc535e6b` |
| `vocab.json` | 2,776,833 | `ca10d7e9fb3ed185` |
| `merges.txt` | 1,671,839 | `599bab5407508877` |
| `tokenizer_config.json` | 10,868 | `c2da771801886ad9` |
| `chat_template.json` | 5,502 | `6f8a6a55027e3da5` |
| `config.json` | 1,505 | `bec4b3d446efa058` |
| `preprocessor_config.json` | 390 | `27225450ac9c6529` |
| `video_preprocessor_config.json` | 385 | `7768af27c1fafa9c` |
| `generation_config.json` | 269 | `1e241830b48b397c` |

---

## 2. File & Component Classification

| Path | Type | Size | Purpose | Referenced By | Classification | Proposed Action |
|---|---|---:|---|---|---|---|
| `app.py` | Python | 4.1 KB | Flask entry point & API routes | Startup command, `tests/test_api.py` | **Essential** | Retain |
| `config/__init__.py`, `config/settings.py` | Python | 1.5 KB | Paths, model ID, limits, server config | `app.py`, `src/*`, `evaluation/benchmark.py` | **Essential** | Retain |
| `src/__init__.py`, `model_loader.py`, `recognizer.py`, `image_processor.py`, `document_processor.py`, `accuracy_evaluator.py` | Python | 36.1 KB | Core single-model OCR & layout pipeline | `app.py`, `tests/*`, `evaluation/*` | **Essential** | Retain |
| `static/index.html`, `style.css`, `script.js` | Frontend | 18.5 KB | Canvas UI, upload preview, results, local benchmark | `app.py`, `tests/test_api.py` | **Essential** | Retain |
| `models/selected_model/*` (10 files) | Model | 4,068.00 MB | Winning `Qwen/Qwen3-VL-2B-Instruct` weights, tokenizer & processor | `src/model_loader.py` | **Essential** | Retain all 10 files |
| `tests/*.py` (5 files) | Tests | 11.0 KB | Recognition, upload, full-page & API tests | Developer validation | **Essential** | Retain |
| `evaluation/benchmark.py`, `benchmark_suite.py` | Eval | 12.0 KB | 12-category benchmark & rendering helpers | `tests/*`, evaluation runs | **Essential** | Retain |
| `evaluation/reference_samples/sample_20261126_141424_2411.*` | User Data | 572.4 KB | User-submitted handwriting evaluation sample | `/api/eval_samples` | **Essential** | Retain (Protected) |
| `evaluation/results/*.json` (2 files) | Results | 41.8 KB | Model comparison & V3 final benchmark JSONs | `reports/*` | **Essential** | Retain |
| `reports/MODEL_SELECTION_REPORT.md`, `SCRIPTSENSE_FINAL_REPORT.md` | Docs | 25.7 KB | Model comparison & V3 final report | Documentation | **Essential** | Retain |
| `README.md`, `requirements.txt`, `.gitignore` | Config/Doc | 1.1 KB | Setup guide, dependencies, git rules | Repo maintenance | **Essential** | Retain (update `requirements.txt`) |
| `venv/` | Venv | 4,543.75 MB | Active CUDA Python 3.12 environment | All execution | **Essential** | Retain (prune unused `protobuf`) |
| `uploads/.gitkeep` | Placeholder | 0 B | Runtime upload folder placeholder | `.gitignore` | **Uncertain / Structural** | Retain (0 B) |
| `__pycache__/`, `config/__pycache__/`, `src/__pycache__/`, `evaluation/__pycache__/` | Bytecode | 60.8 KB | Python `.pyc` compiled bytecode caches | Regenerated automatically by Python | **Unnecessary** | Quarantine -> Remove |
| `models/torch_cache/` | Empty Dir | 0 B | Empty cache directory pre-created by `settings.py` | `config/settings.py` | **Unnecessary** | Quarantine -> Remove |
| `protobuf` (pip package) | Package | ~2.5 MB | SentencePiece protobuf support (used by rejected TrOCR-small) | Not imported anywhere statically or dynamically | **Unnecessary** | Uninstall from `venv` & remove from `requirements.txt` |
