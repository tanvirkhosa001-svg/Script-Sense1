"""Flask API & error-handling tests for ScriptSense V3."""
import base64
import io
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app as app_module
from config.settings import REFERENCE_SAMPLES_DIR
from evaluation.benchmark_suite import render_doc


def _png_bytes(img_bgr):
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).save(buf, format="PNG")
    return buf.getvalue()


def run():
    client = app_module.app.test_client()

    # Health & static assets
    r_idx = client.get("/")
    assert r_idx.status_code == 200 and b"/static/script.js" in r_idx.data
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/script.js").status_code == 200

    health = client.get("/api/health").get_json()
    assert health["status"] == "ok" and health["model_ready"] is True
    assert health["model_id"] == "Qwen/Qwen3-VL-2B-Instruct"
    print("[PASS] Static UI & /api/health:", health)

    # JSON canvas POST
    img = render_doc(["ScriptSense V3 API works."], "segoepr.ttf", 48, 1000)
    b64 = "data:image/png;base64," + base64.b64encode(_png_bytes(img)).decode()
    rj = client.post("/api/recognize", json={"image": b64}).get_json()
    assert "ScriptSense V3 API works." in rj["text"]
    assert rj["model_id"] == "Qwen/Qwen3-VL-2B-Instruct"
    print("[PASS] POST /api/recognize (JSON):", repr(rj["text"]))

    # Personal sample evaluation endpoint + cleanup
    reval = client.post(
        "/api/eval_samples",
        data={"reference": "ScriptSense V3 API works.", "file": (io.BytesIO(_png_bytes(img)), "sample.png")},
        content_type="multipart/form-data",
    )
    assert reval.status_code == 200, reval.data
    ev_json = reval.get_json()
    assert ev_json["record"]["cer"] == 0.0
    sid = ev_json["record"]["id"]
    for p in REFERENCE_SAMPLES_DIR.glob(f"{sid}*"):
        p.unlink(missing_ok=True)
    print("[PASS] POST /api/eval_samples verified.")

    # Blank & error handling
    blank = np.full((240, 500, 3), 255, dtype=np.uint8)
    rb = client.post(
        "/api/recognize",
        data={"file": (io.BytesIO(_png_bytes(blank)), "blank.png")},
        content_type="multipart/form-data",
    ).get_json()
    assert rb["text"] == "" and rb["lines"] == []

    bad_ext = client.post("/api/recognize", data={"file": (io.BytesIO(b"abc"), "bad.txt")}, content_type="multipart/form-data")
    assert bad_ext.status_code == 400 and "e:\\" not in bad_ext.get_data(as_text=True).lower()
    corrupt = client.post("/api/recognize", data={"file": (io.BytesIO(b"notimg"), "bad.png")}, content_type="multipart/form-data")
    assert corrupt.status_code == 400 and "e:\\" not in corrupt.get_data(as_text=True).lower()
    print("[PASS] Blank image & error handling passed cleanly.")


if __name__ == "__main__":
    run()
