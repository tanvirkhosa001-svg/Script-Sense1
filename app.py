"""ScriptSense V3 Flask Application — Single-Model Handwriting & Full-Page OCR."""
from flask import Flask, jsonify, request

from config.settings import (
    ALLOWED_EXTS,
    MAX_UPLOAD_BYTES,
    SERVER_HOST,
    SERVER_PORT,
)
from src.accuracy_evaluator import list_personal_samples, save_personal_sample
from src.document_processor import extract_pdf_pages
from src.image_processor import decode_bytes
from src.model_loader import get_model_status
from src.recognizer import decode_data_url, recognize_pages

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


def _parse_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in ("1", "true", "yes", "on")


def _extract_pages_from_request():
    """Extract ordered BGR page images and options from JSON canvas or multipart image/PDF upload."""
    if request.content_type and "multipart/form-data" in request.content_type:
        suggest = _parse_bool(request.form.get("suggest_correction", False))
        files = [f for f in request.files.getlist("file") if f and f.filename]
        if not files:
            files = [f for f in request.files.getlist("files") if f and f.filename]
        if not files:
            raise ValueError("No image or PDF file uploaded.")

        pages = []
        for f in files:
            ext = "." + f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
            if ext not in ALLOWED_EXTS:
                raise ValueError("Unsupported file format. Use JPG, JPEG, PNG, WEBP, BMP, or PDF.")
            raw = f.read()
            if not raw:
                raise ValueError("Uploaded file is empty.")
            if ext == ".pdf":
                pages.extend(extract_pdf_pages(raw))
            else:
                pages.append(decode_bytes(raw))
        return pages, suggest

    data = request.get_json(silent=True) or {}
    suggest = _parse_bool(data.get("suggest_correction", False))
    if "image" not in data or not isinstance(data["image"], str):
        raise ValueError("Invalid request payload.")
    return [decode_data_url(data["image"])], suggest


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/health")
def api_health():
    samples = list_personal_samples()
    count = samples["summary"]["count"] if samples["summary"] else 0
    return jsonify(status="ok", personal_eval_samples=count, **get_model_status())


@app.post("/api/recognize")
def api_recognize():
    try:
        pages, suggest = _extract_pages_from_request()
        return jsonify(recognize_pages(pages, suggest_correction=suggest))
    except FileNotFoundError:
        return jsonify(error="Selected model weights are missing inside models/selected_model/."), 503
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception:
        return jsonify(error="Could not process that document. Please check the file and try again."), 400


@app.get("/api/eval_samples")
def api_list_eval_samples():
    return jsonify(list_personal_samples())


@app.post("/api/eval_samples")
def api_eval_sample():
    """Evaluate a personal handwriting sample against reference text and save metrics locally."""
    try:
        pages, _ = _extract_pages_from_request()
        if request.content_type and "multipart/form-data" in request.content_type:
            ref = (request.form.get("reference") or "").strip()
        else:
            data = request.get_json(silent=True) or {}
            ref = (data.get("reference") or "").strip()
        if not ref:
            return jsonify(error="Reference transcription is required."), 400

        res = recognize_pages(pages, suggest_correction=False)
        record = save_personal_sample(pages, ref, res)
        return jsonify(record=record, recognition=res)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception:
        return jsonify(error="Could not evaluate personal sample."), 400


if __name__ == "__main__":
    import os
    port = int(os.environ.get("SCRIPTSENSE_PORT", SERVER_PORT))
    app.run(host=SERVER_HOST, port=port, debug=False)
