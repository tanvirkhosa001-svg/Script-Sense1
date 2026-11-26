"""Full-page, multi-paragraph, ruled perspective photo, and dense 16-line chunked page tests."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.benchmark_suite import render_doc
from src.accuracy_evaluator import evaluate_prediction
from src.recognizer import recognize_image


def run():
    # 1. Ruled notebook page with perspective desk border and uneven illumination
    full_lines = [
        "Study Notes: Machine Learning",
        "",
        "Neural networks learn layered features",
        "from large collections of real examples.",
        "Gradient descent updates model weights",
        "step by step to reduce prediction error.",
        "",
        "Key points to review before Friday:",
        "1. Check validation accuracy honestly.",
        "2. Avoid overfitting on small datasets.",
        "3. Test complete pages in reading order.",
    ]
    target1 = "\n".join(l for l in full_lines if l)
    img1 = render_doc(
        full_lines, "segoepr.ttf", 42, 1350, line_spacing=24,
        bg_color=(249, 244, 228), ink_color=(26, 40, 88),
        ruled=True, uneven_light=True, perspective_desk=True, baseline_jitter=True,
    )
    r1 = recognize_image(img1)
    m1 = evaluate_prediction(r1["text"], target1)
    assert m1["cer"] <= 0.02, f"Full page failed (CER={m1['cer']}): {r1['text']}"
    print(f"[PASS] Full perspective-warped ruled notebook page CER={m1['cer']} time={r1['processing_time_s']}s")

    # 2. Dense 16-line chunked page (triggers non-overlapping document layout chunking)
    dense_lines = [f"Line {i:02d}: Complete page coverage without truncation." for i in range(1, 17)]
    img2 = render_doc(dense_lines, "segoepr.ttf", 38, 1300, line_spacing=20)
    r2 = recognize_image(img2)
    m2 = evaluate_prediction(r2["text"], "\n".join(dense_lines))
    assert "Line 01:" in r2["text"] and "Line 16:" in r2["text"], f"Truncated dense page: {r2['text']}"
    assert m2["cer"] <= 0.03, f"Dense page CER={m2['cer']}: {r2['text']}"
    print(f"[PASS] Dense 16-line chunked full page CER={m2['cer']} lines={len(r2['text'].splitlines())} time={r2['processing_time_s']}s")


if __name__ == "__main__":
    run()
