"""Uniform 12-category benchmark dataset and metric helpers for ScriptSense V3."""
import os
import re
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = r"C:\Windows\Fonts"


def levenshtein(seq1, seq2):
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if seq1[i - 1] == seq2[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def compute_cer(pred: str, target: str) -> float:
    pred_n = " ".join(pred.split())
    targ_n = " ".join(target.split())
    if not targ_n:
        return 0.0 if not pred_n else 1.0
    return levenshtein(pred_n, targ_n) / len(targ_n)


def compute_wer(pred: str, target: str) -> float:
    pw = pred.split()
    tw = target.split()
    if not tw:
        return 0.0 if not pw else 1.0
    return levenshtein(pw, tw) / len(tw)


def compute_punctuation_acc(pred: str, target: str) -> float:
    p_marks = re.findall(r"[.,!?;:\-/'\"()%$#]", pred)
    t_marks = re.findall(r"[.,!?;:\-/'\"()%$#]", target)
    if not t_marks:
        return 1.0 if not p_marks else 0.0
    dist = levenshtein(p_marks, t_marks)
    return max(0.0, 1.0 - dist / len(t_marks))


def compute_word_pr(pred: str, target: str) -> tuple[float, float]:
    pw, tw = pred.split(), target.split()
    if not pw and not tw:
        return 1.0, 1.0
    if not pw or not tw:
        return 0.0, 0.0
    cp, ct = Counter(pw), Counter(tw)
    tp = sum((cp & ct).values())
    return tp / len(pw), tp / len(tw)


def load_font(name: str, size: int):
    path = os.path.join(FONT_DIR, name)
    if os.path.exists(path):
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_doc(
    lines: list[tuple[str, str, int]] | list[str],
    default_font: str = "segoepr.ttf",
    default_size: int = 44,
    width: int = 1280,
    line_spacing: int = 24,
    bg_color=(255, 255, 255),
    ink_color=(22, 24, 30),
    rotate_deg: float = 0.0,
    ruled: bool = False,
    uneven_light: bool = False,
    blur_k: int = 0,
    low_contrast: bool = False,
    perspective_desk: bool = False,
    baseline_jitter: bool = False,
) -> np.ndarray:
    margin_x, margin_y = 65, 55
    norm_lines: list[tuple[str, str, int]] = []
    for item in lines:
        if isinstance(item, tuple):
            norm_lines.append(item)
        else:
            norm_lines.append((item, default_font, default_size))

    step_h = default_size + line_spacing
    height = margin_y * 2 + step_h * max(1, len(norm_lines)) + 30
    pil_img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(pil_img)

    if ruled:
        for y in range(margin_y + default_size, height - 20, step_h):
            draw.line([(20, y), (width - 20, y)], fill=(175, 195, 225), width=2)
        draw.line([(48, 0), (48, height)], fill=(230, 175, 175), width=2)

    rng = np.random.default_rng(123)
    y = margin_y
    for txt, fname, fsize in norm_lines:
        if txt == "":
            y += int(step_h * 0.75)
            continue
        font = load_font(fname, fsize)
        dy = int(rng.integers(-4, 5)) if baseline_jitter else 0
        dx = int(rng.integers(-6, 7)) if baseline_jitter else 0
        draw.text((margin_x + dx, y + dy), txt, font=font, fill=ink_color)
        y += step_h

    arr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    if uneven_light:
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        illum = 0.62 + 0.38 * np.cos(xx / max(1, w) * 2.1) * np.sin(yy / max(1, h) * 1.7 + 0.4)
        noise = rng.normal(0, 4, arr.shape)
        arr = np.clip(arr.astype(np.float32) * illum[..., None] + noise, 0, 255).astype(np.uint8)

    if low_contrast:
        arr = np.clip(148 + (arr.astype(np.float32) - 128) * 0.40, 0, 255).astype(np.uint8)

    if rotate_deg != 0.0:
        h, w = arr.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), rotate_deg, 1.0)
        arr = cv2.warpAffine(arr, m, (w, h), borderValue=bg_color[::-1])

    if perspective_desk:
        h, w = arr.shape[:2]
        pad = 100
        canvas = np.full((h + 2 * pad, w + 2 * pad, 3), (62, 54, 48), dtype=np.uint8)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[pad + 22, pad + 16], [pad + w - 16, pad + 28], [pad + w + 8, pad + h - 10], [pad - 10, pad + h - 20]])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(arr, M, (w + 2 * pad, h + 2 * pad), borderValue=(62, 54, 48))
        mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (w + 2 * pad, h + 2 * pad))
        arr = np.where(mask[..., None] > 0, warped, canvas)

    if blur_k > 0:
        arr = cv2.GaussianBlur(arr, (blur_k, blur_k), 0)

    return arr


def build_uniform_12_suite() -> list[tuple[str, str, list[np.ndarray]]]:
    """Return 12 standardized evaluation tasks matching Section 9 categories."""
    long_para = [
        "Education is the most powerful weapon",
        "which you can use to change the world.",
        "Good OCR should read full paragraphs",
        "from top to bottom without skipping lines",
        "or inventing unrelated words when strokes",
        "are slightly tilted or connected together.",
    ]
    full_page = [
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
    p1 = ["Page One Notes", "First paragraph of page one.", "Second line ends cleanly."]
    p2 = ["Page Two Notes", "Continued on page two.", "Final line on page two."]
    printed_textbook = [
        "Chapter 4: Linear Algebra Basics",
        "A matrix A of size m x n maps vectors",
        "from R^n into R^m via y = Ax + b.",
        "Eigenvalues satisfy det(A - kI) = 0.",
    ]
    mixed_items = [
        ("Patient Name: Aarav K. Patel", "arial.ttf", 40),
        ("Notes: Needs follow-up on Monday!", "segoesc.ttf", 44),
        ("Prescribed Dose: 250mg twice daily.", "arial.ttf", 40),
        ("Signed: Dr. M. Rao (26/11/2026)", "segoepr.ttf", 42),
    ]

    return [
        ("1_handwritten_word", "Education",
         [render_doc(["Education"], "segoepr.ttf", 56, 700)]),
        ("2_handwritten_sentence", "Education is the most powerful weapon.",
         [render_doc(["Education is the most powerful weapon."], "segoepr.ttf", 46, 1300)]),
        ("3_long_paragraph", "\n".join(long_para),
         [render_doc(long_para, "Inkfree.ttf", 44, 1350, line_spacing=22, baseline_jitter=True)]),
        ("4_cursive_connected", "Handwriting recognition works better now.",
         [render_doc(["Handwriting recognition works better now."], "segoesc.ttf", 46, 1350)]),
        ("5_notebook_handwriting", "Meet me at 5 PM tomorrow.\nBring the blue notebook!",
         [render_doc(["Meet me at 5 PM tomorrow.", "Bring the blue notebook!"],
                     "segoepr.ttf", 46, 1200, bg_color=(248, 243, 224),
                     ink_color=(32, 48, 96), ruled=True, uneven_light=True, rotate_deg=2.2)]),
        ("6_full_page_handwriting", "\n".join(l for l in full_page if l),
         [render_doc(full_page, "segoepr.ttf", 42, 1350, line_spacing=24,
                     bg_color=(249, 244, 228), ink_color=(26, 40, 88),
                     ruled=True, uneven_light=True, baseline_jitter=True)]),
        ("7_multi_page_handwriting", "\n".join(p1 + p2),
         [render_doc(p1, "segoepr.ttf", 46, 1100), render_doc(p2, "segoepr.ttf", 46, 1100)]),
        ("8_printed_textbook", "\n".join(printed_textbook),
         [render_doc(printed_textbook, "times.ttf", 42, 1300)]),
        ("9_photographed_document", "Photographed page with desk border.\nPerspective warp keeps lines readable.",
         [render_doc(["Photographed page with desk border.", "Perspective warp keeps lines readable."],
                     "segoepr.ttf", 44, 1250, bg_color=(246, 241, 225),
                     uneven_light=True, perspective_desk=True)]),
        ("10_mixed_hw_printed", "\n".join(t for t, _, _ in mixed_items),
         [render_doc(mixed_items, width=1300, line_spacing=28)]),
        ("11_numbers_punctuation", "Invoice #42: 26/11/2026 - $1,250.75 (50% off!)\nCodes: 4096, 1984, 735.",
         [render_doc(["Invoice #42: 26/11/2026 - $1,250.75 (50% off!)", "Codes: 4096, 1984, 735."],
                     "segoepr.ttf", 42, 1450)]),
        ("12_low_quality_photo", "The quick brown fox\njumps over the lazy dog",
         [render_doc(["The quick brown fox", "jumps over the lazy dog"],
                     "Inkfree.ttf", 48, 1100, rotate_deg=-3.5, low_contrast=True, blur_k=3)]),
    ]
