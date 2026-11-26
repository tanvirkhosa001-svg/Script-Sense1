"""Core single-model recognition tests: words, sentences, cursive, polylines, verbatim preservation."""
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.benchmark_suite import render_doc
from src.accuracy_evaluator import evaluate_prediction
from src.recognizer import recognize_image


def run():
    # 1. Verbatim unusual names, misspellings, math, and abbreviations (no silent grammar correction)
    img1 = render_doc([
        "Dr. Aarav K. Patel - 26/11/2026",
        "Note: teh colour of x^2 + 3y = 14",
    ], "segoepr.ttf", 44, 1200)
    r1 = recognize_image(img1, suggest_correction=True)
    assert "teh" in r1["text"] and "Aarav" in r1["text"], f"Verbatim check failed: {r1}"
    assert r1["suggested_text"] is not None, "Optional correction should be returned separately"
    assert r1["model_id"] == "Qwen/Qwen3-VL-2B-Instruct"
    print("[PASS] Verbatim non-hallucination + separate optional correction:", repr(r1["text"]))

    # 2. Connected cursive handwriting
    img2 = render_doc(["Education is the most powerful weapon."], "segoesc.ttf", 48, 1300)
    r2 = recognize_image(img2)
    m2 = evaluate_prediction(r2["text"], "Education is the most powerful weapon.")
    assert m2["cer"] == 0.0, f"Cursive failed: {r2['text']}"
    print("[PASS] Cursive connected sentence CER=0.0")

    # 3. Hand-drawn OpenCV polylines ("CAT 7")
    canvas = np.full((300, 700, 3), 255, dtype=np.uint8)
    strokes = [
        [(110, 95), (75, 100), (60, 145), (75, 195), (115, 200)],
        [(145, 200), (175, 95), (205, 200)], [(155, 160), (195, 160)],
        [(230, 100), (310, 100)], [(270, 100), (270, 200)],
        [(390, 105), (460, 105), (415, 200)],
    ]
    for st in strokes:
        cv2.polylines(canvas, [np.array(st, np.int32)], False, (22, 22, 26), 8, cv2.LINE_AA)
    r3 = recognize_image(canvas)
    assert r3["text"].strip() == "CAT 7", f"Polyline CAT 7 failed: {r3['text']}"
    print("[PASS] OpenCV polyline drawing -> 'CAT 7'")

    # 4. Printed text + numbers + symbols using the SAME single model
    img4 = render_doc(["Invoice #42: Total $1,250.75 (50% off!)"], "arial.ttf", 44, 1250)
    r4 = recognize_image(img4)
    m4 = evaluate_prediction(r4["text"], "Invoice #42: Total $1,250.75 (50% off!)")
    assert m4["cer"] == 0.0, f"Printed/numbers failed: {r4['text']}"
    print("[PASS] Printed + numbers + symbols via single model CER=0.0")

    # 5. Dense unreadable scribble triggers [unclear] instead of fabricated words
    img5 = render_doc(["Hello"], "segoepr.ttf", 58, 900)
    rng = np.random.default_rng(99)
    pts = np.column_stack([np.linspace(320, 620, 80) + rng.normal(0, 12, 80), 85 + rng.normal(0, 18, 80)]).astype(np.int32)
    cv2.polylines(img5, [pts], False, (20, 20, 25), 5, cv2.LINE_AA)
    r5 = recognize_image(img5)
    assert "[unclear]" in r5["text"] and r5["uncertain"], f"Unclear marking failed: {r5}"
    print("[PASS] Unreadable scribble marked as [unclear]:", repr(r5["text"]))


if __name__ == "__main__":
    run()
