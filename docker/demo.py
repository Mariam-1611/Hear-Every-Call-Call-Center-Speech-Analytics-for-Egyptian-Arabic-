"""Print the saved MGB-3 evaluation and a small prediction error sample.

This report runner deliberately does not claim to execute ASR inference.
"""
import csv
from pathlib import Path

ROOT = Path("/app/results")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    rows = read_csv(ROOT / "model_comparison.csv")
    print("Saved MGB-3 test-set evaluation (131 clips per model)")
    print("Metrics are loaded from the committed evaluation report; no inference is run.\n")
    fields = ["model", "wer_pct", "cer_pct", "code_switch_f1_pct", "mean_rtf"]
    print(" | ".join(fields))
    print(" | ".join("---" for _ in fields))
    for row in rows:
        print(" | ".join(row.get(field, "") for field in fields))

    print("\nFull error analysis summary:")
    print((ROOT / "error_analysis.md").read_text(encoding="utf-8"))
    print("All 655 model/clip error records are in /app/results/error_analysis_all_test.csv")
    print("Project stages and remaining Docker gaps are documented in /app/PROJECT_STATUS.md")

    charts = sorted((ROOT / "figures").glob("*.svg"))
    print("\nIncluded charts:")
    for chart in charts:
        if chart.stat().st_size:
            print(f"- {chart.name} (see /app/results/figures/{chart.name})")

    prediction_path = ROOT / "predictions" / "asr_results_artst_v2_lora.csv"
    examples = read_csv(prediction_path)
    print(f"\nPrediction error examples from {prediction_path.name}:")
    print("record_id | reference | hypothesis")
    for row in examples[:3]:
        print(f"{row.get('record_id', '')} | {row.get('ref', '')} | {row.get('hyp', '')}")


if __name__ == "__main__":
    main()
