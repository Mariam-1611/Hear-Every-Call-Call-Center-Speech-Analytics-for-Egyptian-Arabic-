"""Build a single catalog of MGB-3 ASR runs and the Qwen validation pilot."""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRED = ROOT / "Model_phase" / "outputs" / "predictions"
REPORTS = ROOT / "Model_phase" / "reports"
OUT = REPORTS / "mgb3_model_comparison_all.csv"

FIELDS = [
    "model", "split", "training_scope", "augmentation_scope", "evaluation_audio",
    "clips", "wer_pct", "cer_pct", "code_switch_precision_pct",
    "code_switch_recall_pct", "code_switch_f1_pct", "reference_english_words",
    "semantic_similarity_cosine", "mean_rtf", "result_file", "notes",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def scores(rows: list[dict[str, str]]) -> dict:
    refs = [r.get("ref", "") or "" for r in rows]
    hyps = [r.get("hyp", "") or "" for r in rows]
    wer_err = sum(edit_distance(ref.split(), hyp.split()) for ref, hyp in zip(refs, hyps))
    wer_den = sum(len(ref.split()) for ref in refs)
    cer_err = sum(edit_distance(list(ref), list(hyp)) for ref, hyp in zip(refs, hyps))
    cer_den = sum(len(ref) for ref in refs)
    ref_english = [w for text in refs for w in text.split() if re.fullmatch(r"[a-z0-9']+", w) and not w.isdigit()]
    hyp_english = [w for text in hyps for w in text.split() if re.fullmatch(r"[a-z0-9']+", w) and not w.isdigit()]
    ref_counts, hyp_counts = Counter(ref_english), Counter(hyp_english)
    tp = sum((ref_counts & hyp_counts).values())
    precision = tp / sum(hyp_counts.values()) if hyp_counts else 0.0
    recall = tp / sum(ref_counts.values()) if ref_counts else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    sims = [float(r["semantic_sim"]) for r in rows if r.get("semantic_sim") not in (None, "")]
    rtfs = [float(r["rtf"]) for r in rows if r.get("rtf") not in (None, "")]
    return {
        "clips": len(rows), "wer_pct": round(100 * wer_err / wer_den, 2) if wer_den else 0.0,
        "cer_pct": round(100 * cer_err / cer_den, 2) if cer_den else 0.0,
        "code_switch_precision_pct": round(100 * precision, 2),
        "code_switch_recall_pct": round(100 * recall, 2),
        "code_switch_f1_pct": round(100 * f1, 2),
        "reference_english_words": len(ref_english),
        "semantic_similarity_cosine": round(sum(sims) / len(sims), 3) if sims else "",
        "mean_rtf": round(sum(rtfs) / len(rtfs), 3) if rtfs else "",
    }


def main() -> None:
    baseline_path = REPORTS / "mgb3_model_comparison_full_test.csv"
    baseline = read_csv(baseline_path)
    output: list[dict] = []
    for row in baseline:
        output.append({
            "model": row["model"], "split": "test", "training_scope": row["training_scope"],
            "augmentation_scope": "none", "evaluation_audio": "clean",
            "clips": row["test_clips"], "wer_pct": row["wer_pct"], "cer_pct": row["cer_pct"],
            "code_switch_precision_pct": row["code_switch_precision_pct"],
            "code_switch_recall_pct": row["code_switch_recall_pct"],
            "code_switch_f1_pct": row["code_switch_f1_pct"],
            "reference_english_words": row["reference_english_words"],
            "semantic_similarity_cosine": row["semantic_similarity_cosine"], "mean_rtf": row["mean_rtf"],
            "result_file": "reports/mgb3_model_comparison_full_test.csv",
            "notes": ("Historical CTC row retained for audit." if "CTC" in row["model"] else "Original clean-audio full-test comparison."),
        })

    extra_runs = [
        ("artst_v2 + LoRA (train augmentation)", "asr_results_artst_v2_lora_train_augmented_v1.csv", "LoRA trained on MGB-3 train; checkpoint selected on clean validation", "train_time", "clean", "Archived v1 exploratory run; fixed per-record transform repeats each epoch and timing shift may clip speech. No measured gain."),
        ("Whisper-small + LoRA (train augmentation)", "asr_results_whisper_small_lora_train_augmented_v1.csv", "LoRA trained on MGB-3 train; checkpoint selected on clean validation", "train_time", "clean", "Archived v1 exploratory run; fixed per-record transform repeats each epoch and timing shift may clip speech. No measured gain."),
        ("ArTST v2 zero-shot (inference perturbation stress)", "asr_results_artst_v2_inference_perturbed.csv", "Pretrained checkpoint; no MGB-3 fine-tuning", "inference_time_stress_test", "perturbed", "Not a train-augmentation result. Perturbations were applied directly to held-out test audio."),
        ("Whisper Large-v3-Turbo external CS (inference perturbation stress)", "asr_results_whisper_large_v3_turbo_inference_perturbed.csv", "External code-switch checkpoint; no MGB-3 fine-tuning", "inference_time_stress_test", "perturbed", "Not a train-augmentation result. Perturbations were applied directly to held-out test audio."),
        ("Whisper-small zero-shot (clean rerun)", "asr_results_whisper_small_zeroshot_clean_rerun.csv", "OpenAI pretrained checkpoint; no MGB-3 fine-tuning", "none", "clean", "Clean-audio rerun retained separately; canonical baseline remains the earlier saved run."),
    ]
    expected_ids = None
    saved_semantics = {
        "asr_results_artst_v2_lora_train_augmented_v1.csv": 0.864,
        "asr_results_whisper_small_lora_train_augmented_v1.csv": 0.829,
        "asr_results_whisper_small_zeroshot_clean_rerun.csv": 0.801,
        "asr_results_artst_v2_lora_train_augmented_v2.csv": 0.869,
        "asr_results_whisper_small_lora_train_augmented_v2.csv": 0.833,
    }
    for model, filename, training, aug, audio, note in extra_runs:
        path = PRED / filename
        rows = read_csv(path)
        ids = {r.get("record_id") for r in rows}
        if len(rows) != 131 or len(ids) != 131:
            raise ValueError(f"Expected 131 unique test rows in {filename}; got {len(rows)} rows / {len(ids)} IDs")
        if expected_ids is None:
            expected_ids = ids
        elif ids != expected_ids:
            raise ValueError(f"Test record IDs differ in {filename}")
        output.append({"model": model, "split": "test", "training_scope": training,
                       "augmentation_scope": aug, "evaluation_audio": audio,
                       **scores(rows), "semantic_similarity_cosine": saved_semantics.get(filename, scores(rows)["semantic_similarity_cosine"]),
                       "result_file": f"outputs/predictions/{filename}", "notes": note})

    # Corrected v2 train-augmentation outputs are added when the notebooks have been rerun.
    for model, filename in [
        ("ArTST v2 + LoRA (train augmentation v2)", "asr_results_artst_v2_lora_train_augmented_v2.csv"),
        ("Whisper-small + LoRA (train augmentation v2)", "asr_results_whisper_small_lora_train_augmented_v2.csv"),
    ]:
        path = PRED / filename
        if path.exists():
            rows = read_csv(path)
            ids = {r.get("record_id") for r in rows}
            if len(rows) != 131 or len(ids) != 131 or (expected_ids is not None and ids != expected_ids):
                raise ValueError(f"Corrected v2 results must contain the same 131 unique test IDs: {filename}")
            row_scores = scores(rows)
            output.append({"model": model, "split": "test",
                           "training_scope": "LoRA trained on MGB-3 train; checkpoint selected on clean validation",
                           "augmentation_scope": "train_time_v2", "evaluation_audio": "clean",
                           **row_scores,
                           "semantic_similarity_cosine": saved_semantics.get(filename, row_scores["semantic_similarity_cosine"]),
                           "result_file": f"outputs/predictions/{filename}",
                           "notes": "Corrected pitch/noise augmentation; fresh seeded draws per training fetch; validation/test audio clean."})

    qwen = read_csv(REPORTS / "qwen3_asr_validation_pilot_metrics.csv")[0]
    output.append({
        "model": qwen["model"], "split": "validation_pilot", "training_scope": "Zero-shot; no MGB-3 fine-tuning",
        "augmentation_scope": "none", "evaluation_audio": "clean", "clips": qwen["clips_scored"],
        "wer_pct": qwen["wer_pct"], "cer_pct": qwen["cer_pct"],
        "code_switch_precision_pct": qwen["code_switch_precision_pct"],
        "code_switch_recall_pct": qwen["code_switch_recall_pct"], "code_switch_f1_pct": qwen["code_switch_f1_pct"],
        "reference_english_words": qwen["reference_english_words"], "semantic_similarity_cosine": "",
        "mean_rtf": qwen["mean_rtf"], "result_file": "reports/qwen3_asr_validation_pilot_metrics.csv",
        "notes": "Validation-only pilot; not directly comparable with the 131-clip test rows.",
    })
    REPORTS.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(output)
    print(f"Saved {len(output)} model/run rows to {OUT}")


if __name__ == "__main__":
    main()
