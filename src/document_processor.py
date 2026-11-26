"""Document layout analysis, multi-page PDF rendering, and non-overlapping reading-order chunking."""
import cv2
import numpy as np

from config.settings import MAX_LINES_PER_REGION, MAX_PDF_PAGES, PDF_RENDER_DPI
from src.image_processor import find_boxes, split_lines


def extract_pdf_pages(pdf_bytes: bytes, dpi: int = PDF_RENDER_DPI, max_pages: int = MAX_PDF_PAGES) -> list[np.ndarray]:
    """Render all pages of a PDF locally using pypdfium2 into BGR numpy arrays."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_bytes)
    n_pages = min(len(doc), max_pages)
    if n_pages == 0:
        raise ValueError("Uploaded PDF contains no pages.")
    scale = dpi / 72.0
    pages: list[np.ndarray] = []
    for i in range(n_pages):
        bitmap = doc[i].render(scale=scale)
        pil = bitmap.to_pil().convert("RGB")
        pages.append(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR))
    return pages


def _detect_columns(boxes: list[list[int]], img_w: int) -> list[list[list[int]]]:
    """Detect left-to-right columns when a clear vertical whitespace gutter splits the page."""
    if len(boxes) < 12:
        return [boxes]
    heights = [b[3] - b[1] for b in boxes if (b[3] - b[1]) >= 8]
    med_h = float(np.median(heights)) if heights else 24.0
    min_x, max_x = min(b[0] for b in boxes), max(b[2] for b in boxes)
    span_w = max_x - min_x
    if span_w < 0.45 * img_w:
        return [boxes]

    col_occ = np.zeros(img_w + 1, dtype=np.int32)
    for x1, y1, x2, y2 in boxes:
        if (y2 - y1) >= 0.45 * med_h:
            col_occ[max(0, x1):min(img_w, x2)] += 1

    left_lim = min_x + int(0.25 * span_w)
    right_lim = min_x + int(0.75 * span_w)
    min_gutter = max(40, int(2.6 * med_h))

    gutters = []
    cur_start = None
    for x in range(left_lim, right_lim):
        if col_occ[x] == 0:
            if cur_start is None:
                cur_start = x
        elif cur_start is not None:
            if x - cur_start >= min_gutter:
                gutters.append((cur_start, x))
            cur_start = None
    if cur_start is not None and right_lim - cur_start >= min_gutter:
        gutters.append((cur_start, right_lim))

    if not gutters:
        return [boxes]

    splits = [int((g[0] + g[1]) / 2) for g in gutters]
    bounds = [0] + splits + [img_w + 1]
    cols = []
    for i in range(len(bounds) - 1):
        c_boxes = [b for b in boxes if bounds[i] <= (b[0] + b[2]) / 2.0 < bounds[i + 1]]
        if len(c_boxes) >= 3:
            cols.append(c_boxes)
    return cols if len(cols) >= 2 else [boxes]


def segment_document_layout(binary: np.ndarray, max_lines_per_region: int = MAX_LINES_PER_REGION) -> list[dict]:
    """Segment a page into non-overlapping reading-order regions (columns -> paragraphs -> line bands)."""
    h, w = binary.shape
    boxes = find_boxes(binary)
    if not boxes:
        return []

    columns = _detect_columns(boxes, w)
    regions: list[dict] = []

    for col_boxes in columns:
        lines = split_lines(col_boxes)
        if not lines:
            continue
        line_bounds = [
            (min(b[0] for b in ln), min(b[1] for b in ln), max(b[2] for b in ln), max(b[3] for b in ln))
            for ln in lines
        ]
        gaps = [max(0, line_bounds[i + 1][1] - line_bounds[i][3]) for i in range(len(line_bounds) - 1)]
        pos_gaps = [g for g in gaps if g > 0]
        med_gap = float(np.median(pos_gaps)) if pos_gaps else 12.0
        med_line_h = float(np.median([lb[3] - lb[1] for lb in line_bounds]))

        para_groups: list[list[int]] = [[0]]
        for i, g in enumerate(gaps):
            if g > max(1.65 * med_gap, 0.75 * med_line_h):
                para_groups.append([i + 1])
            else:
                para_groups[-1].append(i + 1)

        for p_idx, grp in enumerate(para_groups):
            for start in range(0, len(grp), max_lines_per_region):
                sub = grp[start:start + max_lines_per_region]
                sub_lines = [lines[idx] for idx in sub]
                rx1 = max(0, min(line_bounds[idx][0] for idx in sub) - 10)
                ry1 = max(0, min(line_bounds[idx][1] for idx in sub) - 8)
                rx2 = min(w, max(line_bounds[idx][2] for idx in sub) + 10)
                ry2 = min(h, max(line_bounds[idx][3] for idx in sub) + 8)
                regions.append({
                    "bbox": [rx1, ry1, rx2, ry2],
                    "lines": sub_lines,
                    "paragraph_break_before": (p_idx > 0 and start == 0),
                })

    return regions
