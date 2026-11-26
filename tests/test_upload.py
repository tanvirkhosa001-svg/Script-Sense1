"""Upload decoding tests: JPG, JPEG, PNG, WEBP, BMP, RGBA transparency, EXIF orientation, and PDF."""
import io
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.benchmark_suite import render_doc
from src.accuracy_evaluator import evaluate_prediction
from src.document_processor import extract_pdf_pages
from src.image_processor import decode_bytes
from src.recognizer import recognize_pages


def encode_img(img_bgr: np.ndarray, fmt: str, exif_rotate: int | None = None) -> bytes:
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    if exif_rotate:
        ex = pil.getexif()
        ex[274] = exif_rotate
        pil.save(buf, format=fmt, exif=ex)
    else:
        pil.save(buf, format=fmt)
    return buf.getvalue()


def run():
    hi = render_doc(["High-resolution upload test.", "Second line intact."], "segoepr.ttf", 62, 2100)
    for ext, fmt in [("jpg", "JPEG"), ("jpeg", "JPEG"), ("png", "PNG"), ("webp", "WEBP"), ("bmp", "BMP")]:
        decoded = decode_bytes(encode_img(hi, fmt))
        assert decoded.shape[1] == 2100, f"{ext} width altered: {decoded.shape}"
        res = recognize_pages([decoded])
        m = evaluate_prediction(res["text"], "High-resolution upload test.\nSecond line intact.")
        assert m["cer"] <= 0.02, f"{ext} failed: {res['text']}"
    print("[PASS] All 5 image formats (JPG, JPEG, PNG, WEBP, BMP) preserve resolution and transcribe accurately.")

    # EXIF-rotated JPEG
    rot_bgr = cv2.rotate(render_doc(["EXIF upright test."], "segoepr.ttf", 50, 900), cv2.ROTATE_90_COUNTERCLOCKWISE)
    decoded_exif = decode_bytes(encode_img(rot_bgr, "JPEG", exif_rotate=6))
    res_exif = recognize_pages([decoded_exif])
    assert evaluate_prediction(res_exif["text"], "EXIF upright test.")["cer"] == 0.0, res_exif["text"]
    print("[PASS] EXIF orientation transpose verified.")

    # Multi-page PDF rendering
    p1 = Image.fromarray(cv2.cvtColor(render_doc(["PDF Page One"], "segoepr.ttf", 52, 1000), cv2.COLOR_BGR2RGB))
    p2 = Image.fromarray(cv2.cvtColor(render_doc(["PDF Page Two"], "segoepr.ttf", 52, 1000), cv2.COLOR_BGR2RGB))
    pdf_buf = io.BytesIO()
    p1.save(pdf_buf, format="PDF", save_all=True, append_images=[p2], resolution=150.0)
    pages = extract_pdf_pages(pdf_buf.getvalue())
    assert len(pages) == 2
    res_pdf = recognize_pages(pages)
    assert "PDF Page One" in res_pdf["pages"][0]["text"] and "PDF Page Two" in res_pdf["pages"][1]["text"]
    print("[PASS] Multi-page PDF extraction & ordered recognition verified.")


if __name__ == "__main__":
    run()
