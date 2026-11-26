"""Single-model ScriptSense V3 recognition pipeline powered exclusively by Qwen3-VL-2B-Instruct."""
import base64
import time
import cv2
import numpy as np
import torch
from PIL import Image

from config.settings import MAX_NEW_TOKENS, MODEL_ID, MODEL_NAME, UNCERTAIN_CHAR_THRESHOLD
from src.document_processor import segment_document_layout
from src.image_processor import decode_bytes, preprocess_variants
from src.model_loader import DEVICE, load_model

VERBATIM_OCR_PROMPT = (
    "Transcribe ALL visible text in this image verbatim, line by line, in reading order. "
    "Preserve original spelling, capitalization, numbers, punctuation, and line breaks exactly as written—"
    "even if misspelled or unusual. Do NOT correct grammar, do NOT guess or invent unreadable words, "
    "and do NOT add any explanation or markdown. If a word or scribble is truly illegible, output [unclear]."
)


def decode_data_url(data_url: str) -> np.ndarray:
    raw = base64.b64decode(data_url.split(",")[-1])
    return decode_bytes(raw)


def _calibrated_token_confs(gen_ids: torch.Tensor, scores_tuple) -> list[float]:
    """Calibrate per-token confidence using top probability and top-2 probability margin."""
    confs = []
    for step_idx, logits in enumerate(scores_tuple):
        if step_idx >= len(gen_ids):
            break
        probs = torch.softmax(logits[0].float(), dim=-1)
        tok_id = int(gen_ids[step_idx])
        p1 = float(probs[tok_id].item())
        top2 = torch.topk(probs, k=2).values
        best_other = float(top2[1].item()) if abs(float(top2[0].item()) - p1) < 1e-6 else float(top2[0].item())
        margin = max(0.0, p1 - best_other)
        confs.append(float(np.clip(0.65 * p1 + 0.35 * margin, 0.0, 0.999)))
    return confs


def _extract_uncertain_words(lines_data: list[dict], thresh: float = UNCERTAIN_CHAR_THRESHOLD) -> list[dict]:
    uncertain = []
    for ln_idx, ln in enumerate(lines_data):
        cur_word, cur_probs = [], []
        for c in ln.get("chars", []):
            if c["c"] in (" ", "\n", "\t"):
                if cur_word:
                    w = "".join(cur_word)
                    mp = min(cur_probs)
                    if mp < thresh or "[unclear]" in w:
                        uncertain.append({"line": ln_idx + 1, "word": w, "confidence": round(mp, 3)})
                    cur_word, cur_probs = [], []
            else:
                cur_word.append(c["c"])
                cur_probs.append(float(c["p"]))
        if cur_word:
            w = "".join(cur_word)
            mp = min(cur_probs)
            if mp < thresh or "[unclear]" in w:
                uncertain.append({"line": ln_idx + 1, "word": w, "confidence": round(mp, 3)})
    return uncertain


def _optional_correction_pass(raw_text: str) -> str | None:
    """Optional separate text correction pass; never modifies the primary verbatim transcription."""
    if not raw_text.strip():
        return None
    proc, mdl, _ = load_model()
    prompt = (
        "Lightly fix only obvious OCR spelling or spacing typos in the following text while keeping "
        "the author's names, numbers, meaning, and line breaks intact. Return ONLY the corrected text:\n\n"
        + raw_text
    )
    msg = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    txt_in = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[txt_in], padding=True, return_tensors="pt").to(mdl.device)
    with torch.inference_mode():
        out = mdl.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    gen_ids = out[:, inputs.input_ids.shape[1]:]
    return proc.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()


def _encode_annotated(note: np.ndarray) -> str | None:
    ok, png = cv2.imencode(".png", note)
    return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode() if ok else None


def recognize_image(img_bgr: np.ndarray, suggest_correction: bool = False) -> dict:
    """Run full-page preprocessing, layout analysis, and single-model Qwen3-VL recognition on one image."""
    t0 = time.perf_counter()
    prep = preprocess_variants(img_bgr)
    note_img, b = prep["bgr"], prep["binary"]
    regions = segment_document_layout(b)

    if not regions:
        return {
            "text": "",
            "suggested_text": None,
            "lines": [],
            "confidence": 0.0,
            "uncertain": False,
            "uncertain_words": [],
            "low_conf_count": 0,
            "annotated": None,
            "model_name": MODEL_NAME,
            "model_id": MODEL_ID,
            "device": DEVICE,
            "processing_time_s": round(time.perf_counter() - t0, 3),
            "preprocessing": {
                "page_warped": prep["page_warped"],
                "skew_angle": prep["skew_angle"],
                "variant_used": "none",
            },
        }

    proc, mdl, _ = load_model()
    total_lines = sum(len(r["lines"]) for r in regions)
    h_img, w_img = b.shape
    note = note_img.copy()
    use_enhanced = prep["contrast"] < 95.0
    variant_used = "enhanced_clahe" if use_enhanced else "warped_original"

    if (
        total_lines <= 10
        and len(regions) <= 2
        and max(h_img, w_img) <= 1500
        and not any(r["paragraph_break_before"] for r in regions[1:])
    ):
        src_img = cv2.cvtColor(prep["enhanced"], cv2.COLOR_GRAY2RGB) if use_enhanced else cv2.cvtColor(note_img, cv2.COLOR_BGR2RGB)
        pass_regions = [
            {
                "bbox": [0, 0, w_img, h_img],
                "rgb": src_img,
                "lines": [ln for r in regions for ln in r["lines"]],
                "paragraph_break_before": False,
            }
        ]
    else:
        pass_regions = []
        for reg in regions:
            x1, y1, x2, y2 = reg["bbox"]
            rgb = (
                cv2.cvtColor(prep["enhanced"][y1:y2, x1:x2], cv2.COLOR_GRAY2RGB)
                if use_enhanced
                else cv2.cvtColor(note_img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            )
            pass_regions.append(
                {
                    "bbox": reg["bbox"],
                    "rgb": rgb,
                    "lines": reg["lines"],
                    "paragraph_break_before": reg["paragraph_break_before"],
                }
            )

    all_line_dicts: list[dict] = []
    all_conf: list[float] = []
    paragraph_texts: list[str] = []

    for reg in pass_regions:
        pil_img = Image.fromarray(reg["rgb"])
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": VERBATIM_OCR_PROMPT},
                ],
            }
        ]
        txt_in = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[txt_in], images=[pil_img], padding=True, return_tensors="pt").to(mdl.device)
        with torch.inference_mode():
            out = mdl.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
            )

        gen_ids = out.sequences[0, inputs.input_ids.shape[1]:]
        tok_confs = _calibrated_token_confs(gen_ids, out.scores)
        pieces = [proc.tokenizer.decode([int(tid)], skip_special_tokens=True) for tid in gen_ids]

        cur_chars: list[dict] = []
        region_lines: list[dict] = []
        for piece, p in zip(pieces, tok_confs):
            if not piece:
                continue
            for ch in piece:
                if ch == "\r":
                    continue
                if ch == "\n":
                    while cur_chars and cur_chars[-1]["c"] == " ":
                        cur_chars.pop()
                    if cur_chars:
                        region_lines.append({"text": "".join(x["c"] for x in cur_chars), "chars": cur_chars})
                        cur_chars = []
                else:
                    if not cur_chars and ch == " ":
                        continue
                    c_prob = 0.25 if "[unclear]" in piece else round(p, 3)
                    cur_chars.append({"c": ch, "p": c_prob})
                    if ch != " ":
                        all_conf.append(c_prob)
        if cur_chars:
            while cur_chars and cur_chars[-1]["c"] == " ":
                cur_chars.pop()
            if cur_chars:
                region_lines.append({"text": "".join(x["c"] for x in cur_chars), "chars": cur_chars})

        for rl in region_lines:
            txt_ln = rl["text"]
            start = 0
            while True:
                pos = txt_ln.find("[unclear]", start)
                if pos == -1:
                    break
                for ci in range(pos, pos + len("[unclear]")):
                    if ci < len(rl["chars"]):
                        rl["chars"][ci]["p"] = 0.25
                start = pos + len("[unclear]")

        if reg["paragraph_break_before"] and paragraph_texts:
            paragraph_texts.append("")
        for rl in region_lines:
            paragraph_texts.append(rl["text"])
            all_line_dicts.append(rl)

        rx1, ry1, rx2, ry2 = reg["bbox"]
        for ln in reg["lines"]:
            lx1 = max(0, min(bx[0] for bx in ln) - 4)
            ly1 = max(0, min(bx[1] for bx in ln) - 4)
            lx2 = min(w_img, max(bx[2] for bx in ln) + 4)
            ly2 = min(h_img, max(bx[3] for bx in ln) + 4)
            cv2.rectangle(note, (lx1, ly1), (lx2, ly2), (175, 195, 230), 1)
        reg_conf = (
            float(np.mean([c["p"] for rl in region_lines for c in rl["chars"] if c["c"] != " "]))
            if region_lines
            else 0.0
        )
        box_col = (40, 90, 230) if reg_conf >= UNCERTAIN_CHAR_THRESHOLD else (30, 120, 235)
        if rx1 > 0 or ry1 > 0 or rx2 < w_img or ry2 < h_img:
            cv2.rectangle(note, (rx1, ry1), (rx2, ry2), box_col, 2)
        if region_lines:
            cv2.putText(
                note,
                region_lines[0]["text"][:48],
                (max(4, rx1 + 4), max(20, ry1 + 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                box_col,
                2,
                cv2.LINE_AA,
            )

    raw_text = "\n".join(paragraph_texts)
    suggested_text = _optional_correction_pass(raw_text) if (suggest_correction and raw_text) else None
    uncertain_words = _extract_uncertain_words(all_line_dicts, thresh=UNCERTAIN_CHAR_THRESHOLD)
    chars_non_space = [c for ln in all_line_dicts for c in ln.get("chars", []) if c["c"] != " "]
    low_conf_count = sum(1 for c in chars_non_space if c["p"] < UNCERTAIN_CHAR_THRESHOLD)

    return {
        "text": raw_text,
        "suggested_text": suggested_text,
        "lines": all_line_dicts,
        "confidence": round(float(np.mean(all_conf)), 3) if all_conf else 0.0,
        "uncertain": bool((all_conf and float(np.mean(all_conf)) < UNCERTAIN_CHAR_THRESHOLD) or low_conf_count > 0 or "[unclear]" in raw_text),
        "uncertain_words": uncertain_words,
        "low_conf_count": low_conf_count,
        "annotated": _encode_annotated(note),
        "model_name": MODEL_NAME,
        "model_id": MODEL_ID,
        "device": DEVICE,
        "processing_time_s": round(time.perf_counter() - t0, 3),
        "preprocessing": {
            "page_warped": prep["page_warped"],
            "skew_angle": prep["skew_angle"],
            "variant_used": variant_used,
        },
    }


def recognize_pages(pages: list[np.ndarray], suggest_correction: bool = False) -> dict:
    """Process one or many document pages in exact page order using the single selected model."""
    t0 = time.perf_counter()
    page_results = []
    all_texts = []
    all_confs = []

    for idx, img in enumerate(pages, start=1):
        res = recognize_image(img, suggest_correction=suggest_correction)
        res["page"] = idx
        page_results.append(res)
        if res.get("text"):
            all_texts.append(f"--- Page {idx} ---\n{res['text']}" if len(pages) > 1 else res["text"])
        if res.get("confidence", 0.0) > 0:
            all_confs.append(res["confidence"])

    first = page_results[0] if page_results else {}
    combined_suggested = None
    if suggest_correction and any(p.get("suggested_text") for p in page_results):
        parts = []
        for p in page_results:
            st = p.get("suggested_text") or p.get("text") or ""
            parts.append(f"--- Page {p['page']} ---\n{st}" if len(pages) > 1 else st)
        combined_suggested = "\n\n".join(parts)

    return {
        "text": "\n\n".join(all_texts),
        "suggested_text": combined_suggested,
        "page_count": len(page_results),
        "pages": page_results,
        "lines": first.get("lines", []),
        "confidence": round(float(np.mean(all_confs)), 3) if all_confs else 0.0,
        "annotated": first.get("annotated"),
        "model_name": MODEL_NAME,
        "model_id": MODEL_ID,
        "uncertain": any(p.get("uncertain") for p in page_results),
        "uncertain_words": [
            {"page": p["page"], **uw} for p in page_results for uw in p.get("uncertain_words", [])
        ],
        "low_conf_count": sum(p.get("low_conf_count", 0) for p in page_results),
        "device": DEVICE,
        "processing_time_s": round(time.perf_counter() - t0, 3),
    }
