"""Supporting OpenCV/Pillow image preprocessing for ScriptSense V3."""
import io
import cv2
import numpy as np
from PIL import Image, ImageOps

from config.settings import MAX_IMAGE_DIM


def _odd(n: int) -> int:
    return n if n % 2 == 1 else n + 1


def decode_bytes(raw: bytes, max_dim: int = MAX_IMAGE_DIM) -> np.ndarray:
    """Decode raw image bytes (JPG, JPEG, PNG, WEBP, BMP) with EXIF orientation and white alpha compositing."""
    if not raw:
        raise ValueError("Empty image data.")
    try:
        pil = Image.open(io.BytesIO(raw))
        pil = ImageOps.exif_transpose(pil)
        if pil.mode in ("RGBA", "LA") or (pil.mode == "P" and "transparency" in pil.info):
            rgba = pil.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            pil = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            pil = pil.convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read that image. Supported formats: JPG, JPEG, PNG, WEBP, BMP, PDF.")
    s = max_dim / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0 else img


def detect_and_warp_page(img_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Detect bright document page boundaries on a darker background and apply 4-point perspective warp."""
    h, w = img_bgr.shape[:2]
    if min(h, w) < 120:
        return img_bgr, False

    border = np.concatenate([img_bgr[0, :], img_bgr[-1, :], img_bgr[:, 0], img_bgr[:, -1]])
    border_luma = float(np.median(cv2.cvtColor(border.reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY)))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    interior_luma = float(np.percentile(gray, 75))

    if not (border_luma < 145.0 and (interior_luma - border_luma) > 40.0):
        return img_bgr, False

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh_val = int(np.clip((border_luma + interior_luma) * 0.5, 40, 220))
    _, thresh = cv2.threshold(blur, thresh_val, 255, cv2.THRESH_BINARY)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img_bgr, False
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 0.25 * h * w or area > 0.985 * h * w:
        return img_bgr, False

    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    pts = approx.reshape(4, 2).astype(np.float32) if len(approx) == 4 else cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)

    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered = np.array([pts[np.argmin(s)], pts[np.argmin(diff)], pts[np.argmax(s)], pts[np.argmax(diff)]], dtype=np.float32)

    wA = np.linalg.norm(ordered[2] - ordered[3])
    wB = np.linalg.norm(ordered[1] - ordered[0])
    hA = np.linalg.norm(ordered[1] - ordered[2])
    hB = np.linalg.norm(ordered[0] - ordered[3])
    maxW, maxH = int(max(wA, wB)), int(max(hA, hB))
    if maxW < 100 or maxH < 100:
        return img_bgr, False

    dst = np.array([[0, 0], [maxW - 1, 0], [maxW - 1, maxH - 1], [0, maxH - 1]], dtype=np.float32)
    warped = cv2.warpPerspective(img_bgr, cv2.getPerspectiveTransform(ordered, dst), (maxW, maxH), borderValue=(255, 255, 255))
    if warped.shape[0] > 24 and warped.shape[1] > 24:
        warped = warped[4:-4, 4:-4]
    return warped, True


def _suppress_ruled_lines(norm_gray: np.ndarray) -> np.ndarray:
    h, w = norm_gray.shape
    dark = (255 - norm_gray).astype(np.uint8)
    min_h_len = max(90, int(0.28 * w))
    h_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_h_len, 1)))
    if (h_lines > 20).sum() > int(0.35 * w):
        v_support = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
        out = norm_gray.copy()
        out[(h_lines > 18) & (v_support < 24)] = 255
        min_v_len = max(90, int(0.45 * h))
        v_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_v_len)))
        if (v_lines > 20).sum() > int(0.45 * h):
            h_support = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
            out[(v_lines > 18) & (h_support < 24)] = 255
        return out
    return norm_gray


def _estimate_skew(binary: np.ndarray) -> float:
    h, w = binary.shape
    scale = min(1.0, 600.0 / max(h, w))
    small = cv2.resize(binary, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else binary
    sh, sw = small.shape
    best_ang, best_var = 0.0, float(np.var(small.sum(axis=1)))

    for ang in np.arange(-15.0, 15.1, 1.0):
        m = cv2.getRotationMatrix2D((sw / 2, sh / 2), float(ang), 1.0)
        rot = cv2.warpAffine(small, m, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        v = float(np.var(rot.sum(axis=1)))
        if v > best_var:
            best_var, best_ang = v, float(ang)

    for ang in np.arange(best_ang - 0.8, best_ang + 0.81, 0.2):
        m = cv2.getRotationMatrix2D((sw / 2, sh / 2), float(ang), 1.0)
        rot = cv2.warpAffine(small, m, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        v = float(np.var(rot.sum(axis=1)))
        if v > best_var:
            best_var, best_ang = v, float(ang)
    return best_ang


def _rotate_image(img: np.ndarray, angle: float, border) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)


def preprocess_variants(img_bgr: np.ndarray) -> dict:
    """Produce page-corrected, deskewed image variants (original BGR, grayscale, enhanced CLAHE, binary)."""
    warped, page_warped = detect_and_warp_page(img_bgr)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    inverted = False
    if float(np.median(border)) < 95.0 and float((gray < 110).mean()) > 0.60:
        gray = 255 - gray
        warped = 255 - warped
        inverted = True

    bg_k = _odd(max(31, min(h, w) // 12))
    bg = cv2.GaussianBlur(
        cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))),
        (bg_k, bg_k),
        0,
    )
    bg_spread = float(np.percentile(bg, 90) - np.percentile(bg, 15))
    uniform_bg = (bg_spread < 24.0) and (float(np.percentile(gray, 80)) > 230.0)

    if uniform_bg:
        norm = gray.copy()
        enhanced = gray.copy()
    else:
        norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
        norm = _suppress_ruled_lines(norm)
        enhanced = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(norm)

    blurred = cv2.GaussianBlur(norm, (3, 3), 0)
    otsu_t, b_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contrast = float(np.percentile(norm, 99) - float(norm.min()))

    if contrast < 18.0 or otsu_t > 248:
        binary = np.zeros_like(norm)
    elif uniform_bg:
        binary = b_otsu
    else:
        block = _odd(max(25, min(h, w) // 22))
        b_adap = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 10
        )
        if contrast < 115.0:
            binary = b_otsu if otsu_t < 225 else b_adap
        else:
            binary = cv2.bitwise_and(b_otsu, b_adap) if otsu_t < 215 else b_adap

    if binary.mean() > 127:
        binary = 255 - binary

    skew_angle = 0.0
    if (binary > 0).sum() > 50:
        best_ang = _estimate_skew(binary)
        if abs(best_ang) >= 0.6:
            skew_angle = best_ang
            warped = _rotate_image(warped, best_ang, border=(255, 255, 255))
            gray = _rotate_image(gray, best_ang, border=255)
            norm = _rotate_image(norm, best_ang, border=255)
            enhanced = _rotate_image(enhanced, best_ang, border=255)
            binary = _rotate_image(binary, best_ang, border=0)
            _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)

    return {
        "bgr": warped,
        "grayscale": gray,
        "norm_gray": norm,
        "enhanced": enhanced,
        "binary": binary,
        "page_warped": page_warped,
        "skew_angle": round(float(skew_angle), 2),
        "uniform_bg": uniform_bg,
        "inverted": inverted,
        "contrast": round(contrast, 1),
    }


def find_boxes(b: np.ndarray) -> list[list[int]]:
    h_img, w_img = b.shape
    _, _, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    raw = []
    for x, y, w, h, area in st[1:]:
        if area < 5:
            continue
        if (w > 0.90 * w_img and h > 0.90 * h_img) or (w > 0.50 * w_img and h <= 5):
            continue
        if (y <= 2 or y + h >= h_img - 2) and w > 0.35 * w_img and h <= 8:
            continue
        raw.append((int(x), int(y), int(x + w), int(y + h), int(area)))
    if not raw:
        return []

    tall = [y2 - y1 for _, y1, _, y2, a in raw if a >= 14 and (y2 - y1) >= 6]
    med_h = float(np.median(tall)) if tall else float(np.median([y2 - y1 for _, y1, _, y2, _ in raw]))
    min_area = max(5, int(0.006 * med_h * med_h))
    return [[x1, y1, x2, y2] for x1, y1, x2, y2, a in raw if a >= min_area]


def split_lines(boxes: list[list[int]]) -> list[list[list[int]]]:
    if not boxes:
        return []
    heights = [y2 - y1 for _, y1, _, y2 in boxes]
    large_h = [h for h in heights if h >= 8]
    med_h = float(np.median(large_h)) if large_h else float(np.median(heights))

    main = [bx for bx in boxes if (bx[3] - bx[1]) >= 0.40 * med_h]
    small = [bx for bx in boxes if (bx[3] - bx[1]) < 0.40 * med_h]
    if not main:
        main, small = boxes, []

    main_sorted = sorted(main, key=lambda b: (b[1] + b[3]) / 2.0)
    lines: list[list[list[int]]] = [[main_sorted[0]]]
    for bx in main_sorted[1:]:
        cy = (bx[1] + bx[3]) / 2.0
        cur_ys = [(c[1] + c[3]) / 2.0 for c in lines[-1]]
        cur_cy = float(np.median(cur_ys))
        cur_h = float(np.median([c[3] - c[1] for c in lines[-1]]))
        if abs(cy - cur_cy) <= max(10.0, 0.65 * max(med_h, cur_h)):
            lines[-1].append(bx)
        else:
            lines.append([bx])

    line_stats = [
        (min(b[1] for b in ln), max(b[3] for b in ln), float(np.median([(b[1] + b[3]) / 2.0 for b in ln])))
        for ln in lines
    ]
    for sb in small:
        scy = (sb[1] + sb[3]) / 2.0
        best_i, best_d = 0, float("inf")
        for idx, (y1, y2, cy) in enumerate(line_stats):
            dist = 0.0 if (y1 - 0.35 * med_h <= scy <= y2 + 0.35 * med_h) else abs(scy - cy)
            if dist < best_d:
                best_d, best_i = dist, idx
        if best_d <= 1.3 * med_h:
            lines[best_i].append(sb)

    return [sorted(ln, key=lambda b: b[0]) for ln in lines if ln]
