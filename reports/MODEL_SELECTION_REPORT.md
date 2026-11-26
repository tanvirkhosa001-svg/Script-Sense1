# ScriptSense V3 — Model Selection Report

## 1. Candidate Model Inventory

All models present or evaluated inside `e:\scriptsense` prior to V3 consolidation:

| Attribute | 1. EMNIST / MNIST CNN | 2. RapidOCR (PP-OCRv4) | 3. TrOCR-Small-Handwritten | 4. TrOCR-Large-Handwritten | 5. Qwen3-VL-2B-Instruct |
|---|---|---|---|---|---|
| **Model Name** | ScriptSense VGG/ResNet CNN | RapidOCR PP-OCRv4 ONNX | TrOCR Small Handwritten | TrOCR Large Handwritten | Qwen3-VL-2B-Instruct |
| **Exact Identifier** | `models/emnist.pt` (`Net`), `models/mnist.pt` (`NetV2`) | `rapidocr-onnxruntime` v1.4.4 (`ch_PP-OCRv4`) | `microsoft/trocr-small-handwritten` | `microsoft/trocr-large-handwritten` | `Qwen/Qwen3-VL-2B-Instruct` |
| **Architecture** | 2–3 stage Conv2d + BatchNorm + Linear (`28×28` crop classifier) | DBNet text detector + angle cls + SVTR/CRNN ONNX | DeiT-Small ViT encoder + MiniLM/XLM-R decoder | BEiT/ViT-Large encoder + RoBERTa-Large decoder | ViT vision encoder + Qwen3 2B causal VLM decoder |
| **Primary Purpose** | Isolated digit (`0–9`) & alphanumeric (`0–9,A–Z,a–z`) classification | Printed & scene text detection + recognition | Line-level handwritten English OCR | Line-level handwritten English OCR | General multimodal document & handwriting understanding |
| **Handwriting Types** | Disconnected isolated print only | Neat print-like handwriting; struggles on cursive | Neat & moderately cursive single lines | Neat & cursive single lines | Print, cursive, mixed, uneven baseline, rough canvas strokes |
| **Full-Page Capability** | Requires OpenCV line/char segmentation; fails on connected words | Good on printed layouts; scrambles rotated handwriting | Line-level only; requires OpenCV line extraction | Line-level only; requires OpenCV line extraction | Native full-page + layout-chunked dense page reading |
| **Printed-Text Capability** | Weak (`0.3475` CER on textbook; zero punctuation classes) | Strong (`0.000` CER on clean printed text) | Weak (`0.1348` CER on textbook; drops math/symbols) | Moderate (`0.0851` CER on textbook; drops math/symbols) | Strong (`0.000` CER on textbook math & printed forms) |
| **Language Support** | English alphanumeric (`62` classes; `0` punctuation) | Multilingual / English | English (IAM dataset) | English (IAM dataset) | Multilingual + full English symbols/math |
| **Model Disk Size** | `3.38 MB` (`emnist.pt`) + `1.68 MB` (`mnist.pt`); `4.25 GB` cache+data | ~15 MB bundled ONNX inside package | `0.23 GB` weights (`470 MB` HF cache) | `2.08 GB` weights (`4.25 GB` HF cache) | `3.96 GB` weights (`6.37 GB` HF cache) |
| **RAM Usage (Measured)** | `1061.2 MB` RSS | `1132.1 MB` RSS | `1500.5 MB` RSS | `2908.1 MB` RSS | `4427.3 MB` RSS (fp16 load peak; `~812 MB` isolated) |
| **GPU VRAM (RTX 3050)** | `25.0 MB` (or CPU) | `8.1 MB` (ONNX CPU) | `270.4 MB` | `1090.8 MB` | `4301.6 MB` (`float16`, fits 6 GB VRAM) |
| **CPU Performance** | `<0.1s` per image | `~1.6–3.9s` per image | `~0.3–0.8s` per line | `20.80s` per single line | `51.22s` per sentence (`19.65s` load) |
| **Key Limitations** | Cannot read connected cursive, punctuation, or sentences | Weak on rotated/slanted cursive handwriting | Autoregressive looping/hallucination (`"I am terrific awards"`, 48× repeat) | Adds spurious periods (`"Education."`); weak on blurry/printed symbols | Higher VRAM/RAM & slower CPU-only fallback than tiny CNNs |

*Note: PaddleOCR-VL-1.6, PP-StructureV3, Surya OCR, Kraken, Florence-2, and GOT-OCR-2.0 were not installed and therefore are not presented as benchmarked candidates here.*

---

## 2. Uniform 12-Category Benchmark Comparison

All candidate models were evaluated in `evaluation/compare_all_models.py` on the **exact same 12 standardized original images** (`evaluation/results/uniform_model_comparison.json`).

| Evaluation | EMNIST CNN | RapidOCR (PP-OCRv4) | TrOCR-Small-Handwritten | TrOCR-Large-Handwritten | **Qwen3-VL-2B-Instruct** |
|---|---:|---:|---:|---:|---:|
| Handwritten word CER | 0.2222 | **0.0000** | 57.5556* | 0.1111 | **0.0000** |
| Handwritten word WER | 1.0000 | **0.0000** | 48.0000* | 1.0000 | **0.0000** |
| Sentence CER | 0.2105 | **0.0000** | **0.0000** | **0.0000** | **0.0000** |
| Sentence WER | 0.8333 | **0.0000** | **0.0000** | **0.0000** | **0.0000** |
| Long paragraph CER / WER | 0.1333 / 0.5128 | 0.0167 / 0.1026 | **0.0000 / 0.0000** | 0.0167 / 0.0513 | **0.0000 / 0.0000** |
| Cursive recognition (CER / WER) | 0.9024 / 1.0000 | 0.0244 / 0.2000 | **0.0000 / 0.0000** | **0.0000 / 0.0000** | **0.0000 / 0.0000** |
| Full-page recognition (CER / WER) | 0.1275 / 0.5294 | **0.0000 / 0.0000** | 0.0058 / 0.0392 | **0.0000 / 0.0000** | **0.0000 / 0.0000** |
| Multi-page recognition (CER / WER) | 0.1298 / 0.5417 | 0.0076 / 0.0417 | 0.0153 / 0.0833 | 0.0382 / 0.2083 | **0.0000 / 0.0000** |
| Printed textbook CER / WER | 0.3475 / 0.7812 | **0.0000 / 0.0000** | 0.1348 / 0.4688 | 0.0851 / 0.3438 | **0.0000 / 0.0000** |
| Photographed desk page CER | 0.1486 | **0.0000** | **0.0000** | 0.0135 | **0.0000** |
| Mixed HW + printed CER / WER | 0.4385 / 0.8500 | 0.0385 / 0.3000 | 0.0538 / 0.3000 | 0.0231 / 0.2000 | **0.0000 / 0.0000** |
| Numbers & punctuation CER | 0.2714 | **0.0000** | 0.2571 | 0.0857 | **0.0000** |
| Low-quality photo CER | 0.3488 | **0.0000** | 0.4419 | 0.2093 | **0.0000** |
| **Overall Mean CER** | **0.2917** | **0.0089** | **4.8737** | **0.0486** | **0.0000** |
| **Overall Mean WER** | **0.7546** | **0.0620** | **4.2458** | **0.2580** | **0.0000** |
| **Punctuation Accuracy** | 0.6232 | **1.0000** | 0.7262 | 0.6754 | **1.0000** |
| **Exact Match Rate (12 tasks)** | 0.0% (0/12) | 58.3% (7/12) | 33.3% (4/12) | 33.3% (4/12) | **100.0% (12/12)** |
| **Total Suite Processing Time** | 1.25 s | 34.17 s | 4.67 s | 6.53 s | 21.52 s (0.59–3.73 s/task) |
| **Model Weights Size** | 5.06 MB | ~15 MB | 0.23 GB | 2.08 GB | 3.96 GB |
| **Peak VRAM / RAM** | 25 MB / 1061 MB | 8 MB / 1132 MB | 270 MB / 1500 MB | 1091 MB / 2908 MB | 4302 MB / 4427 MB |

*\*`TrOCR-Small` repeated `"Education."` 48 times on the padded single-word crop (`CER=57.5556`).*

---

## 3. Final Selection

- **Winning Model**: **`Qwen/Qwen3-VL-2B-Instruct`**
- **Why It Outperformed All Alternatives**:
  1. **Zero errors across all 12 standardized categories** (`CER = 0.0000`, `WER = 0.0000`, `Punctuation = 1.0000`, `Exact = 12/12`), beating `RapidOCR` (`0.0089` CER, `58.3%` exact), `TrOCR-Large` (`0.0486` CER, `33.3%` exact), `TrOCR-Small` (`4.8737` CER), and `EMNIST CNN` (`0.2917` CER).
  2. **Unified capability**: Reads handwritten words, sentences, cursive, full notebook pages, multi-page documents, printed textbooks with math symbols, mixed printed+handwritten pages, numbers, and punctuation using **one single model**.
  3. **Non-hallucination fidelity**: Earlier direct tests verified it preserves intentional misspellings (`"teh"`, `"colour"`), unfamiliar names (`"Dr. Aarav K. Patel"`), OpenCV hand-drawn polyline strokes (`"CAT 7"`), and emits `[unclear]` on dense unreadable scribbles instead of inventing English sentences.
- **Hardware Requirements**: Runs in `float16` on NVIDIA RTX 3050 6GB GPU (`4.3 GB` peak VRAM, `0.6–3.7 s` per image/page), with automatic CPU fallback (`float32`).
- **Known Limitations**:
  - Slower on CPU-only systems without CUDA (`~51s` per sentence vs `~0.7–3.7s` on RTX 3050 GPU).
  - Requires `~4.3 GB` VRAM in `float16` (addressed on tall/dense pages via OpenCV non-overlapping layout chunking in `document_processor.py`).
  - Synthetic benchmark accuracy (`100%` on these 12 rendered tasks) does not substitute for evaluation on real photographed human handwriting; personal handwriting accuracy is measured separately via the built-in evaluation tool.
