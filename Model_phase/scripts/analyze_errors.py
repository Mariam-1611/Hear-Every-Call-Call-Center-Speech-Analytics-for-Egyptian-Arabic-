"""Generate per-utterance ASR error analysis from saved model predictions."""
import csv
from pathlib import Path

from jiwer import process_words

ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS = ROOT / "Model_phase" / "outputs" / "predictions"
MANIFEST = ROOT / "Data_phase" / "data" / "manifests" / "test_manifest.csv"
REPORTS = ROOT / "Model_phase" / "reports"
MODELS = [
    ("Whisper Large-v3-Turbo (external CS)", "asr_results_whisper.csv"),
    ("ArTST v2 + LoRA", "asr_results_artst_v2_lora.csv"),
    ("ArTST v2 zero-shot", "asr_results_artst_v2.csv"),
    ("Whisper-small + LoRA", "asr_results_whisper_small_lora.csv"),
    ("Whisper-small zero-shot", "asr_results_whisper_small_zeroshot.csv"),
]


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    manifest = {row["record_id"]: row for row in load_rows(MANIFEST)}
    detail_rows = []
    summary_rows = []
    for model, filename in MODELS:
        rows = load_rows(PREDICTIONS / filename)
        for row in rows:
            reference, hypothesis = row["ref"], row["hyp"]
            counts = process_words(reference, hypothesis)
            meta = manifest[row["record_id"]]
            detail_rows.append({
                "model": model,
                "record_id": row["record_id"],
                "source_group": meta["source_group"],
                "reference": reference,
                "hypothesis": hypothesis,
                "row_wer_pct": round(counts.wer * 100, 2),
                "substitutions": counts.substitutions,
                "deletions": counts.deletions,
                "insertions": counts.insertions,
            })
        summary_rows.append({
            "model": model,
            "clips": len(rows),
            "wer_pct": round(sum(r["substitutions"] + r["deletions"] + r["insertions"] for r in detail_rows if r["model"] == model) / max(1, sum(len(r["reference"].split()) for r in detail_rows if r["model"] == model)) * 100, 2),
            "substitutions": sum(r["substitutions"] for r in detail_rows if r["model"] == model),
            "deletions": sum(r["deletions"] for r in detail_rows if r["model"] == model),
            "insertions": sum(r["insertions"] for r in detail_rows if r["model"] == model),
        })

    REPORTS.mkdir(parents=True, exist_ok=True)
    detail_path = REPORTS / "error_analysis_all_test.csv"
    with detail_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=detail_rows[0].keys())
        writer.writeheader()
        writer.writerows(detail_rows)

    md = [
        "# MGB-3 ASR error analysis",
        "",
        "All five model outputs are compared against the same normalized test references. The CSV contains every model/clip pair and its word-level edit counts.",
        "",
        "| Model | Clips | WER | Substitutions | Deletions | Insertions |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        md.append(f"| {row['model']} | {row['clips']} | {row['wer_pct']:.2f}% | {row['substitutions']} | {row['deletions']} | {row['insertions']} |")
    md += [
        "",
        "## Hard cases appearing across models",
        "",
        "These are clips with high per-utterance WER in multiple systems. Use them as representative examples in the report; the full set is retained in the CSV.",
        "",
        "| Record | Source group | Models with row WER ≥ 100% |",
        "|---|---|---:|",
    ]
    by_record = {}
    for row in detail_rows:
        item = by_record.setdefault(row["record_id"], {"source_group": row["source_group"], "models": 0})
        if row["row_wer_pct"] >= 100:
            item["models"] += 1
    hard = sorted(((record, v) for record, v in by_record.items() if v["models"] >= 2), key=lambda x: (-x[1]["models"], x[0]))[:10]
    for record, item in hard:
        md.append(f"| {record} | {item['source_group']} | {item['models']} |")
    md += [
        "",
        "Code-switch F1 should be interpreted with its support size: the MGB-3 test references contain only 19 English words.",
        "",
        "Regenerate with `python Model_phase/scripts/analyze_errors.py` in the project environment.",
    ]
    (REPORTS / "error_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {len(detail_rows)} model/clip rows to {detail_path}")
    print(f"Wrote summary to {REPORTS / 'error_analysis.md'}")


if __name__ == "__main__":
    main()
