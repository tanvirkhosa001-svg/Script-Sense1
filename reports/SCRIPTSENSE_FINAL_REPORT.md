# SCRIPTSENSE V3 — FINAL PROJECT REPORT

## 1. Executive Summary
ScriptSense V3 consolidates the project inside `e:\scriptsense` into a clean, single-model OCR and handwriting transcription system built around **`Qwen/Qwen3-VL-2B-Instruct`**.

After benchmarking all candidate recognition models on an identical 12-category dataset, all unselected models (`EMNIST CNN`, `MNIST CNN`, `RapidOCR`, `TrOCR-Small-Handwritten`, and `TrOCR-Large-Handwritten`), redundant caches (~11.1 GB `models/hf_cache` and ~2.29 GB `data/`), obsolete training/comparison scripts, and unused dependencies were removed. The production application now runs **one unified pretrained model** (`models/selected_model/`) through **one inference pipeline** (`src/recognizer.py`) for handwritten words, complete sentences, cursive writing, full notebook pages, multi-page PDFs, printed textbooks, mixed printed+handwritten pages, numbers, and punctuation.

---

## 2. Initial Project Analysis
Prior to V3 consolidation, ScriptSense contained multiple competing recognition pipelines and model caches:
1. **Mode-routing & multi-model inconsistency**: Running separate engines (`mnist_cnn`, `emnist_cnn`, `rapidocr_printed`, `trocr_small`, `trocr_large`, `qwen3_vl`) produced inconsistent outputs and had previously caused `printed` mode to fall back silently to `trocr_handwritten` while still reporting `printed`.
2. **Weakness of isolated-character CNNs & small TrOCR**:
   - `EMNIST CNN` (`models/emnist.pt`) had `0.0%` test accuracy on lowercase `'c'`, `'o'`, `'s'`, `0.2%` on `'m'`, `11.4%` on `'l'`, and could not segment cursive words (`0.9024` CER on cursive).
   - `TrOCR-Small-Handwritten` suffered from autoregressive looping (`48×` repetition of `"Education."` on padded single-word input) and language-prior hallucinations (`"I am terrific awards"`).
   - `TrOCR-Large-Handwritten` reduced looping (`0.0486` overall CER) but appended spurious periods (`"Education."`), struggled with printed math/symbols (`0.0851` CER), and degraded on low-quality photos (`0.2093` CER).
   - `RapidOCR (PP-OCRv4)` excelled on clean printed text (`0.000` CER) but showed errors on cursive handwriting (`0.200` WER) and mixed handwritten+printed documents (`0.300` WER).
3. **Storage bloat**: `models/hf_cache` consumed `11,095 MB` (duplicate HuggingFace blobs + multiple TrOCR checkpoints) alongside `2,288 MB` of MNIST/EMNIST training datasets in `data/`.

---

## 3. Four-Model Comparison
All candidate architectures present in ScriptSense were evaluated on the exact same 12 original test images (`evaluation/compare_all_models.py` → `evaluation/results/uniform_model_comparison.json`):

1. **EMNIST CNN (`models/emnist.pt`, `Net`)**: Fast (`1.25s` total), tiny (`3.38 MB`), but fundamentally limited to isolated 28×28 characters (`0.2917` CER, `0.7546` WER, `0.0%` exact match). Fails on cursive (`0.9024` CER) and mixed/printed math (`0.3475–0.4385` CER).
2. **RapidOCR (`rapidocr-onnxruntime` 1.4.4, PP-OCRv4 ONNX)**: Strong on printed text and clean digital fonts (`0.0089` CER, `0.0620` WER, `58.3%` exact match), low RAM (`1132 MB`), but makes errors on cursive (`0.200` WER) and mixed printed+handwritten pages (`0.300` WER).
3. **TrOCR-Small (`microsoft/trocr-small-handwritten`) & TrOCR-Large (`microsoft/trocr-large-handwritten`)**: Line-level VisionEncoderDecoder models trained on IAM. `TrOCR-Small` looped 48× on padded single words (`4.8737` mean CER) and failed on low-quality photos (`0.4419` CER). `TrOCR-Large` improved substantially (`0.0486` CER, `0.2580` WER, `33.3%` exact match), but still added spurious punctuation and struggled on printed math (`0.3438` WER), numbers/punctuation (`0.6364` WER), and low-quality photos (`0.5556` WER).
4. **Qwen3-VL-2B-Instruct (`Qwen/Qwen3-VL-2B-Instruct`)**: Multimodal Vision-Language Model (`3.96 GB` weights). Achieved **`0.0000` CER, `0.0000` WER, `100.0%` Punctuation Accuracy, and `12/12 (100.0%)` Exact Match** across all 12 standardized categories, including full notebook pages, cursive, printed textbook math, mixed pages, numbers/punctuation, and blurry low-contrast photos.

---

## 4. Final Model Selection
- **Model Name**: Qwen3-VL-2B-Instruct
- **Exact Model Identifier**: `Qwen/Qwen3-VL-2B-Instruct`
- **Local Storage Path**: `models/selected_model/` (`4,266 MB` total across `model.safetensors`, tokenizer, config, and processor files)
- **Architecture**: Vision Transformer (dynamic resolution patch encoder) + Qwen3 2B causal multimodal decoder (`Qwen3VLForConditionalGeneration`)
- **Provenance**: Official pretrained weights by Qwen (`Qwen/Qwen3-VL-2B-Instruct`), downloaded once and stored offline inside `models/selected_model/`.
- **Selection Reason**: Unmatched accuracy across every handwriting, cursive, full-page, multi-page, printed, mixed, and numeric category using **one single model**, while preserving exact verbatim spelling, unfamiliar names, and `[unclear]` uncertainty marking without inventing English words.

---

## 5. Benchmark Comparison
Measured on identical original test images (`evaluation/results/uniform_model_comparison.json`):

| Evaluation Metric | EMNIST CNN | RapidOCR (PP-OCRv4) | TrOCR-Small-Handwritten | TrOCR-Large-Handwritten | **Qwen3-VL-2B-Instruct** |
|---|---:|---:|---:|---:|---:|
| Handwritten word CER / WER | 0.2222 / 1.0000 | **0.0000 / 0.0000** | 57.5556* / 48.0000* | 0.1111 / 1.0000 | **0.0000 / 0.0000** |
| Sentence CER / WER | 0.2105 / 0.8333 | **0.0000 / 0.0000** | **0.0000 / 0.0000** | **0.0000 / 0.0000** | **0.0000 / 0.0000** |
| Long paragraph CER / WER | 0.1333 / 0.5128 | 0.0167 / 0.1026 | **0.0000 / 0.0000** | 0.0167 / 0.0513 | **0.0000 / 0.0000** |
| Cursive recognition CER / WER | 0.9024 / 1.0000 | 0.0244 / 0.2000 | **0.0000 / 0.0000** | **0.0000 / 0.0000** | **0.0000 / 0.0000** |
| Notebook handwriting CER / WER | 0.2200 / 0.4000 | 0.0200 / 0.1000 | 0.0200 / 0.2000 | **0.0000 / 0.0000** | **0.0000 / 0.0000** |
| Full-page recognition CER / WER | 0.1275 / 0.5294 | **0.0000 / 0.0000** | 0.0058 / 0.0392 | **0.0000 / 0.0000** | **0.0000 / 0.0000** |
| Multi-page recognition CER / WER | 0.1298 / 0.5417 | 0.0076 / 0.0417 | 0.0153 / 0.0833 | 0.0382 / 0.2083 | **0.0000 / 0.0000** |
| Printed textbook CER / WER | 0.3475 / 0.7812 | **0.0000 / 0.0000** | 0.1348 / 0.4688 | 0.0851 / 0.3438 | **0.0000 / 0.0000** |
| Photographed desk page CER | 0.1486 | **0.0000** | **0.0000** | 0.0135 | **0.0000** |
| Mixed HW + printed CER / WER | 0.4385 / 0.8500 | 0.0385 / 0.3000 | 0.0538 / 0.3000 | 0.0231 / 0.2000 | **0.0000 / 0.0000** |
| Numbers & punctuation CER | 0.2714 | **0.0000** | 0.2571 | 0.0857 | **0.0000** |
| Low-quality photo CER | 0.3488 | **0.0000** | 0.4419 | 0.2093 | **0.0000** |
| **Overall Mean CER** | **0.2917** | **0.0089** | **4.8737** | **0.0486** | **0.0000** |
| **Overall Mean WER** | **0.7546** | **0.0620** | **4.2458** | **0.2580** | **0.0000** |
| **Mean Punctuation Accuracy** | 62.32% | **100.00%** | 72.62% | 67.54% | **100.00%** |
| **Exact Match Rate (12 tasks)** | 0.0% (0/12) | 58.3% (7/12) | 33.3% (4/12) | 33.3% (4/12) | **100.0% (12/12)** |
| **Total Suite Processing Time** | 1.25 s | 34.17 s | 4.67 s | 6.53 s | 21.52 s |
| **Model Weights Size** | 5.06 MB | ~15 MB | 0.23 GB | 2.08 GB | 3.96 GB |
| **Peak VRAM / Process RAM** | 25 MB / 1061 MB | 8 MB / 1132 MB | 270 MB / 1500 MB | 1091 MB / 2908 MB | 4302 MB / 4427 MB |

---

## 6. Final Recognition Accuracy
Post-cleanup benchmark run (`evaluation/benchmark.py` → `evaluation/results/v3_final_benchmark.json`) using only `models/selected_model/`:

### A. Synthetic / Rendered Benchmark Results (12 Categories)
- **Mean CER**: `0.0000`
- **Mean WER**: `0.0000`
- **Mean Character Accuracy (`max(0, 1 - CER) * 100`)**: `100.00%`
- **Mean Word Accuracy (`max(0, 1 - WER) * 100`)**: `100.00%`
- **Mean Punctuation Accuracy**: `100.00%`
- **Exact Sentence / Page Match**: `12 / 12` (`100.0%`)
- **Total 12-Category Processing Time (including model load on task 1)**: `25.89 s` (`0.49s – 2.97s` per task after warm load)
- **Dense 16-Line Chunked Full-Page Test (`tests/test_full_page.py`)**: `CER = 0.0000`, `16/16` lines transcribed in reading order (`7.50s`).
- **Perspective-Warped Ruled Notebook Full Page (`tests/test_full_page.py`)**: `CER = 0.0000` (`12.67s`).

### B. Genuine Human Handwriting Results
- **Important disclosure**: No external dataset of genuine photographed personal human handwriting was supplied in `e:\scriptsense` during automated testing. Therefore, **real-world accuracy on personal photographed handwriting is not yet empirically established** by these synthetic/rendered and OpenCV-polyline (`"CAT 7"`) tests.
- Users can measure their own real handwriting directly using the **Personal Handwriting Benchmark** panel in the UI (`POST /api/eval_samples`), which stores samples locally in `evaluation/reference_samples/` and computes CER, WER, Character Accuracy, and Word Accuracy.

---

## 7. Full-Page Recognition
Full-page and multi-page processing is implemented without any secondary neural networks in `src/image_processor.py`, `src/document_processor.py`, and `src/recognizer.py`:
1. **Image Acquisition & PDF Rendering**: Accepts `JPG`, `JPEG`, `PNG`, `WEBP`, `BMP` (up to `3200px` max dimension, EXIF upright transpose, white alpha compositing) and multi-page `PDF` files rendered at `200 DPI` via `pypdfium2`.
2. **Page Boundary & Perspective Correction**: `detect_and_warp_page` detects bright paper contours on darker desk backgrounds and applies a 4-point perspective transform with clean border trimming.
3. **Enhancement & Deskewing**: `preprocess_variants` produces illumination-normalized grayscale, non-destructive ruled-line suppression, CLAHE contrast enhancement (`clipLimit=1.8`), binary ink mask, and projection-variance skew correction (`±15°`).
4. **Layout & Reading-Order Chunking**: `segment_document_layout` detects multi-column whitespace gutters, clusters lines by core `y`-center, detects paragraph breaks, and groups tall/dense pages into **non-overlapping** regions (`max_lines_per_region = 8`) along inter-line whitespace so no lines are skipped, truncated, or duplicated.
5. **Single-Model Inference**: Short/medium single-column pages (`<= 10` lines, `<= 1500px`) run in one unified VLM pass; dense/multi-column pages run chunk-by-chunk in exact reading order and reassemble paragraph breaks.

---

## 8. Architecture
```text
Drawing Canvas (HiDPI) / Uploaded Images / Multi-page PDF
                     │
                     ▼
   src/image_processor.py & src/document_processor.py
   (EXIF decode, 200 DPI PDF, 4-pt page warp, deskew,
    illumination norm, CLAHE, column/paragraph chunking)
                     │
                     ▼
             src/model_loader.py
   (Singleton loader: models/selected_model/ Qwen3-VL-2B)
                     │
                     ▼
              src/recognizer.py
   (Verbatim OCR prompt, margin-calibrated confidence,
    [unclear] flagging, optional separate correction)
                     │
                     ▼
     app.py (Flask) ──▶ static/ (index.html, style.css, script.js)
```

---

## 9. Files Removed
To eliminate multi-model redundancy and reclaim ~13.4 GB of disk space inside `e:\scriptsense`:
- **Removed unselected model caches & weights**:
  - `models/hf_cache/` (~11.1 GB: `trocr-small-handwritten`, `trocr-large-handwritten`, duplicate HF blob copies)
  - `models/mnist.pt`, `models/mnist_v1_backup.pt`, `models/emnist.pt`, `models/emnist_v1_backup.pt`, `models/emnist_v2.pt` (old CNN checkpoints replaced by the single winning model)
  - `data/` (~2.29 GB: raw MNIST & EMNIST datasets used only to train rejected CNNs)
- **Removed obsolete V1/V2 code & scripts**:
  - `model.py`, `train.py`, `recognizer.py` (root), `image_processor.py` (root), `eval_benchmark.py`, `eval_v2_benchmark.py`, `compare_models_v2.py`, `test_app_e2e.py`, `evaluation/compare_all_models.py`, `final_v2_benchmark.json`, `model_comparison_v2.json`, `SCRIPTSENSE_V2_FINAL_REPORT.md`, `samples/` (replaced by organized `src/`, `tests/`, `evaluation/`, `reports/`).
- **Removed unused Python packages from `venv` & `requirements.txt`**:
  - `rapidocr-onnxruntime`, `onnxruntime`, `pyclipper`, `shapely`, `sentencepiece` (only needed by rejected RapidOCR / TrOCR-small XLM-R).

---

## 10. Files Retained
- **`models/selected_model/`**: Single production model (`Qwen/Qwen3-VL-2B-Instruct` weights, tokenizer, config, processor).
- **`config/settings.py`**: Centralized paths, device/precision, token limits, and upload rules.
- **`src/model_loader.py`, `src/image_processor.py`, `src/document_processor.py`, `src/recognizer.py`, `src/accuracy_evaluator.py`**: Clean single-model runtime pipeline and accuracy calculator.
- **`app.py`, `static/{index.html,style.css,script.js}`**: Flask backend and separated frontend UI.
- **`tests/` & `evaluation/`**: Reproducible test suite, uniform comparison record, and V3 benchmark.
- **Runtime packages**: `torch` (`2.14.1+cu126`), `torchvision` (required internally by `Qwen3VLProcessor`), `transformers`, `accelerate`, `flask`, `opencv-python`, `numpy`, `pillow`, `pypdfium2`, `protobuf`, `psutil`.

---

## 11. Final Folder Structure
```text
e:\scriptsense\
├── .gitignore
├── README.md
├── requirements.txt
├── app.py
├── config/
│   ├── __init__.py
│   └── settings.py
├── models/
│   ├── selected_model/
│   │   ├── chat_template.json
│   │   ├── config.json
│   │   ├── generation_config.json
│   │   ├── merges.txt
│   │   ├── model.safetensors
│   │   ├── preprocessor_config.json
│   │   ├── tokenizer.json
│   │   ├── tokenizer_config.json
│   │   ├── video_preprocessor_config.json
│   │   └── vocab.json
│   └── torch_cache/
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
├── evaluation/
│   ├── benchmark.py
│   ├── benchmark_suite.py
│   ├── reference_samples/
│   └── results/
│       ├── uniform_model_comparison.json
│       └── v3_final_benchmark.json
├── reports/
│   ├── MODEL_SELECTION_REPORT.md
│   └── SCRIPTSENSE_FINAL_REPORT.md
├── uploads/
└── venv/
```

---

## 12. Testing Results
All checks ran and passed **after** final cleanup and dependency pruning:
- `tests/test_recognition.py`: **PASS** (verbatim `"Dr. Aarav K. Patel..."` / `"teh colour"`, optional separate correction, cursive sentence `CER=0.0`, OpenCV polyline `"CAT 7"`, printed+numbers+symbols `CER=0.0`, scribble `[unclear]` flagging).
- `tests/test_upload.py`: **PASS** (`JPG`, `JPEG`, `PNG`, `WEBP`, `BMP` resolution preservation & transcription, EXIF orientation transpose, 2-page PDF extraction & ordered transcription).
- `tests/test_full_page.py`: **PASS** (perspective-warped ruled notebook page `CER=0.0` in `12.67s`; dense 16-line chunked page `CER=0.0`, `16/16` lines in `7.50s`).
- `tests/test_api.py`: **PASS** (`GET /`, `/static/style.css`, `/static/script.js`, `/api/health`, JSON `POST /api/recognize`, `POST /api/eval_samples`, blank image, invalid/corrupt file `400` handling).
- `evaluation/benchmark.py`: **PASS** (`12/12` categories exact, `CER=0.0000`, `WER=0.0000`, `25.89s`).
- Live Flask V3 HTTP verification (checked on port `5055` because pre-existing external PID `15232` held port `5000`): **PASS** (`HTTP 200` on `/api/health`, `model_ready: true`).

---

## 13. Hardware and Performance
- **Test Machine**: 12 logical CPU cores, 16 GB system RAM, NVIDIA GeForce RTX 3050 6GB Laptop GPU (`CUDA 12.6`, `float16`).
- **Qwen3-VL-2B-Instruct (GPU `float16`)**:
  - Cold model load (`models/selected_model/`): ~`5–10 s`
  - Single sentence/word inference (warm): `0.49 – 0.77 s`
  - Full-page / multi-line inference (warm): `1.64 – 12.67 s`
  - Peak GPU VRAM: `4301.6 MB` (`4.30 GB` of `6.0 GB`)
- **CPU Fallback (`float32`, when CUDA unavailable)**:
  - Measured on earlier CPU benchmark: `19.65 s` load, `51.22 s` for 1 sentence.

---

## 14. Remaining Limitations
1. Real-world human handwriting accuracy has not yet been measured against personal photographed samples (can be tested immediately via the UI's Personal Handwriting Benchmark).
2. On CPU-only hardware without a CUDA GPU, `Qwen3-VL-2B-Instruct` inference is significantly slower (~`51s` per pass) than GPU execution (`~0.5–3s`).
3. Extremely dense multi-column pages rely on OpenCV whitespace gutter detection; diagonal scribbles across columns can prevent column splitting.

---

## 15. Installation and Execution
In Windows **Command Prompt (`cmd.exe`)** inside `e:\scriptsense`:
```bat
cd /d e:\scriptsense
venv\Scripts\activate.bat
python app.py
```
Then open **http://127.0.0.1:5000** in your browser. *(Note: ensure no previous Python server is already bound to port `5000` before starting `app.py`.)*

Run tests and benchmarks:
```bat
python tests\test_recognition.py
python tests\test_upload.py
python tests\test_full_page.py
python tests\test_api.py
python evaluation\benchmark.py
```

---

## 16. Final Recommendations
1. Upload 5–10 genuine handwritten pages from your own notebooks using the **Personal Handwriting Benchmark** panel to record real-world CER/WER in `evaluation/reference_samples/`.
2. If you later need faster CPU-only execution on machines without CUDA, investigate 4-bit/GGUF quantized variants of `Qwen3-VL-2B-Instruct` inside `models/selected_model/`.
