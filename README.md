# ScriptSense

Single-model handwriting, full-page notebook, printed document, and multi-page PDF transcription powered locally by **Qwen/Qwen3-VL-2B-Instruct**, OpenCV, PyTorch, Pillow, pypdfium2, and Flask.

## Setup (project-local virtual environment)

1. `python -m venv venv`
2. Windows `cmd`: `venv\Scripts\activate.bat` | PowerShell: `.\venv\Scripts\Activate.ps1` | Linux/macOS: `source venv/bin/activate`
3. `pip install -r requirements.txt` (install CUDA `torch` + `torchvision` inside `venv` if using an NVIDIA GPU)

## Run Web Application

- `python app.py`
- Open `http://127.0.0.1:5000`

## Run Tests & Benchmark

- `python tests/test_recognition.py`
- `python tests/test_upload.py`
- `python tests/test_full_page.py`
- `python tests/test_api.py`
- `python evaluation/benchmark.py`
