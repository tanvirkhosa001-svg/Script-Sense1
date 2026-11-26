"""Evaluate the single winning ScriptSense V3 model across all 12 Section 9 categories."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import MODEL_ID, MODEL_NAME, RESULTS_DIR
from evaluation.benchmark_suite import build_uniform_12_suite
from src.accuracy_evaluator import evaluate_prediction, list_personal_samples
from src.model_loader import get_model_status
from src.recognizer import recognize_pages


def main():
    suite = build_uniform_12_suite()
    records = []
    t_all = time.perf_counter()

    for name, target, imgs in suite:
        res = recognize_pages(imgs, suggest_correction=False)
        pred_clean = "\n".join(ln for ln in res["text"].splitlines() if not ln.startswith("--- Page "))
        metrics = evaluate_prediction(pred_clean, target)
        rec = {
            "category": name,
            "pages": len(imgs),
            "confidence": res["confidence"],
            "time_s": res["processing_time_s"],
            "prediction": pred_clean,
            **metrics,
        }
        records.append(rec)
        print(
            f"[{name:24s}] CER={metrics['cer']:.4f} WER={metrics['wer']:.4f} "
            f"CharAcc={metrics['char_accuracy_pct']:6.2f}% Punct={metrics['punctuation_accuracy_pct']:6.2f}% "
            f"Exact={str(metrics['exact']):5s} ({res['processing_time_s']:.2f}s)"
        )

    n = len(records)
    mean_cer = sum(r["cer"] for r in records) / n
    mean_wer = sum(r["wer"] for r in records) / n
    summary = {
        "model_name": MODEL_NAME,
        "model_id": MODEL_ID,
        "hardware": get_model_status(),
        "total_time_s": round(time.perf_counter() - t_all, 2),
        "n_categories": n,
        "mean_cer": round(mean_cer, 4),
        "mean_wer": round(mean_wer, 4),
        "mean_char_accuracy_pct": round(max(0.0, 1.0 - mean_cer) * 100.0, 2),
        "mean_word_accuracy_pct": round(max(0.0, 1.0 - mean_wer) * 100.0, 2),
        "mean_punctuation_accuracy_pct": round(sum(r["punctuation_accuracy_pct"] for r in records) / n, 2),
        "exact_rate": round(sum(1 for r in records if r["exact"]) / n, 4),
        "personal_samples_summary": list_personal_samples().get("summary"),
        "categories": records,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "v3_final_benchmark.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nV3 SUMMARY ({MODEL_NAME}): CER={summary['mean_cer']}, WER={summary['mean_wer']}, "
        f"CharAcc={summary['mean_char_accuracy_pct']}%, Exact={summary['exact_rate']}, Time={summary['total_time_s']}s"
    )
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
