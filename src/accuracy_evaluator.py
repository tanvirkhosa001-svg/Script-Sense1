"""Accuracy metrics (CER, WER, Character/Word/Punctuation Accuracy) and local sample evaluation."""
import json
import re
import time
from collections import Counter
import cv2
import numpy as np

from config.settings import MODEL_ID, MODEL_NAME, REFERENCE_SAMPLES_DIR


def levenshtein(seq1, seq2) -> int:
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
    pw, tw = pred.split(), target.split()
    if not tw:
        return 0.0 if not pw else 1.0
    return levenshtein(pw, tw) / len(tw)


def compute_punctuation_accuracy(pred: str, target: str) -> float:
    p_marks = re.findall(r"[.,!?;:\-/'\"()%$#]", pred)
    t_marks = re.findall(r"[.,!?;:\-/'\"()%$#]", target)
    if not t_marks:
        return 1.0 if not p_marks else 0.0
    return max(0.0, 1.0 - levenshtein(p_marks, t_marks) / len(t_marks))


def compute_word_precision_recall(pred: str, target: str) -> tuple[float, float]:
    pw, tw = pred.split(), target.split()
    if not pw and not tw:
        return 1.0, 1.0
    if not pw or not tw:
        return 0.0, 0.0
    cp, ct = Counter(pw), Counter(tw)
    tp = sum((cp & ct).values())
    return tp / len(pw), tp / len(tw)


def evaluate_prediction(pred: str, reference: str) -> dict:
    cer = compute_cer(pred, reference)
    wer = compute_wer(pred, reference)
    wp, wr = compute_word_precision_recall(pred, reference)
    p_acc = compute_punctuation_accuracy(pred, reference)
    exact = " ".join(pred.split()) == " ".join(reference.split())
    return {
        "cer": round(cer, 4),
        "wer": round(wer, 4),
        "char_accuracy_pct": round(max(0.0, 1.0 - cer) * 100.0, 2),
        "word_accuracy_pct": round(max(0.0, 1.0 - wer) * 100.0, 2),
        "punctuation_accuracy_pct": round(p_acc * 100.0, 2),
        "word_precision": round(wp, 4),
        "word_recall": round(wr, 4),
        "exact": exact,
    }


def save_personal_sample(pages: list[np.ndarray], reference: str, recognition_result: dict) -> dict:
    REFERENCE_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    pred = "\n".join(
        ln for ln in recognition_result.get("text", "").splitlines() if not ln.startswith("--- Page ")
    )
    metrics = evaluate_prediction(pred, reference)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    sample_id = f"sample_{stamp}_{int(time.perf_counter() * 1000) % 10000}"

    for pi, pg in enumerate(pages, start=1):
        cv2.imwrite(str(REFERENCE_SAMPLES_DIR / f"{sample_id}_p{pi}.png"), pg)

    record = {
        "id": sample_id,
        "timestamp": stamp,
        "model_name": MODEL_NAME,
        "model_id": MODEL_ID,
        "page_count": len(pages),
        "reference": reference,
        "prediction": pred,
        "confidence": recognition_result.get("confidence", 0.0),
        "processing_time_s": recognition_result.get("processing_time_s", 0.0),
        **metrics,
    }
    (REFERENCE_SAMPLES_DIR / f"{sample_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def list_personal_samples() -> dict:
    if not REFERENCE_SAMPLES_DIR.exists():
        return {"samples": [], "summary": None}
    items = []
    for jf in sorted(REFERENCE_SAMPLES_DIR.glob("*.json"), reverse=True)[:50]:
        try:
            items.append(json.loads(jf.read_text(encoding="utf-8")))
        except Exception:
            continue
    summary = None
    if items:
        n = len(items)
        mean_cer = sum(x["cer"] for x in items) / n
        mean_wer = sum(x["wer"] for x in items) / n
        summary = {
            "count": n,
            "mean_cer": round(mean_cer, 4),
            "mean_wer": round(mean_wer, 4),
            "mean_char_accuracy_pct": round(max(0.0, 1.0 - mean_cer) * 100.0, 2),
            "exact_rate": round(sum(1 for x in items if x["exact"]) / n, 4),
        }
    return {"samples": items, "summary": summary}
