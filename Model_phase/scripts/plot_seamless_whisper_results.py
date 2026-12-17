"""Create a standalone SVG comparison chart for the Seamless/Whisper MGB-3 runs."""

from __future__ import annotations

import csv
from collections import Counter
from html import escape
from pathlib import Path
import re

import jiwer


ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = ROOT / "Model_phase" / "outputs" / "predictions"
OUT = ROOT / "Model_phase" / "reports" / "figures" / "seamless_whisper_fusion_results.svg"
RUNS = [
    ("SeamlessM4T-v2-Large (zero-shot)", "asr_results_seamless_m4t_v2_large.csv"),
    ("Seamless + Whisper Turbo (zero-shot)", "asr_results_seamless_whisper_fusion_zeroshot.csv"),
    ("Whisper Turbo + LoRA", "asr_results_whisper_large_v3_turbo_lora_clean.csv"),
    ("Seamless + Whisper Turbo + LoRA", "asr_results_seamless_whisper_fusion_lora_clean.csv"),
]


def load_rows(filename: str) -> list[dict[str, str]]:
    with (PRED_DIR / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def english_tokens(text: str) -> list[str]:
    return [w for w in text.split() if re.fullmatch(r"[a-z0-9']+", w) and not w.isdigit()]


def code_switch_f1(refs: list[str], hyps: list[str]) -> float:
    tp = n_ref = n_hyp = 0
    for ref, hyp in zip(refs, hyps):
        rc, hc = Counter(english_tokens(ref)), Counter(english_tokens(hyp))
        tp += sum((rc & hc).values())
        n_ref += sum(rc.values())
        n_hyp += sum(hc.values())
    precision = tp / n_hyp if n_hyp else 0.0
    recall = tp / n_ref if n_ref else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def text(x: float, y: float, value: str, size: int = 13, color: str = "#243247", **attrs: str) -> str:
    extra = " ".join(f'{k.replace("_", "-")}="{escape(v)}"' for k, v in attrs.items())
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, sans-serif" font-size="{size}px" fill="{color}" {extra}>{escape(value)}</text>'


def panel_base(x: int, y: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<rect x="{x}" y="{y}" width="670" height="326" rx="16" fill="#fbfcfe" stroke="#dce4ee"/>',
        text(x + 22, y + 34, title, 17, "#172b4d", font_weight="700"),
        text(x + 22, y + 57, subtitle, 11, "#64748b"),
    ]


def draw_bar_panel(
    parts: list[str],
    x: int,
    y: int,
    values: list[float],
    maximum: float,
    ticks: list[float],
    color: str,
    suffix: str,
    formatter,
) -> None:
    label_x = x + 22
    plot_x = x + 300
    plot_w = 320
    plot_top = y + 93
    row_gap = 47
    for tick in ticks:
        tx = plot_x + plot_w * tick / maximum
        parts.append(f'<line x1="{tx:.1f}" y1="{plot_top - 12}" x2="{tx:.1f}" y2="{plot_top + 3 * row_gap + 22}" stroke="#e3e9f0"/>')
        parts.append(text(tx, plot_top + 4 * row_gap + 15, f"{tick:g}{suffix}", 10, "#64748b", text_anchor="middle"))
    for i, (label, value) in enumerate(zip((r[0] for r in RUNS), values)):
        cy = plot_top + i * row_gap
        parts.append(text(label_x, cy + 6, label, 11, "#334155"))
        bw = plot_w * value / maximum
        parts.append(f'<rect x="{plot_x}" y="{cy - 8}" width="{bw:.2f}" height="17" rx="5" fill="{color}"/>')
        parts.append(text(plot_x + bw + 7, cy + 5, formatter(value), 10, "#334155"))


def main() -> None:
    runs = [(label, load_rows(filename)) for label, filename in RUNS]
    expected_ids = {r["record_id"] for r in runs[0][1]}
    if len(expected_ids) != 131:
        raise ValueError(f"Expected 131 test records, found {len(expected_ids)}")
    summaries = []
    for label, rows in runs:
        if len(rows) != 131 or {r["record_id"] for r in rows} != expected_ids:
            raise ValueError(f"{label} does not contain the same 131 unique test IDs")
        refs = [r["ref"] for r in rows]
        hyps = [r["hyp"] for r in rows]
        summaries.append(
            {
                "label": label,
                "wer": jiwer.wer(refs, hyps) * 100,
                "cer": jiwer.cer(refs, hyps) * 100,
                "cs_f1": code_switch_f1(refs, hyps) * 100,
                "semantic": sum(float(r["semantic_sim"]) for r in rows) / len(rows),
                "rtf": sum(float(r["rtf"]) for r in rows) / len(rows),
            }
        )

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="810" viewBox="0 0 1400 810">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        text(700, 38, "SeamlessM4T and Whisper Large-v3-Turbo on MGB-3", 24, "#172b4d", text_anchor="middle", font_weight="700"),
        text(700, 66, "Held-out test split: 131 clips  ·  code-switch F1 support: 19 English reference words", 13, "#64748b", text_anchor="middle"),
    ]

    # Error-rate panel with paired WER/CER bars.
    x, y = 25, 92
    parts.extend(panel_base(x, y, "Word and character error rates", "Lower is better · percent"))
    plot_x, plot_w, plot_top, row_gap, maximum = x + 300, 320, y + 97, 48, 50
    for tick in (0, 10, 20, 30, 40, 50):
        tx = plot_x + plot_w * tick / maximum
        parts.append(f'<line x1="{tx:.1f}" y1="{plot_top - 15}" x2="{tx:.1f}" y2="{plot_top + 3 * row_gap + 20}" stroke="#e3e9f0"/>')
        parts.append(text(tx, plot_top + 4 * row_gap + 12, f"{tick}%", 10, "#64748b", text_anchor="middle"))
    for i, s in enumerate(summaries):
        cy = plot_top + i * row_gap
        parts.append(text(x + 22, cy + 8, s["label"], 11, "#334155"))
        for offset, key, color in ((-7, "wer", "#3267a8"), (9, "cer", "#50a99a")):
            value = s[key]
            bw = plot_w * value / maximum
            parts.append(f'<rect x="{plot_x}" y="{cy + offset - 6}" width="{bw:.2f}" height="12" rx="4" fill="{color}"/>')
            parts.append(text(plot_x + bw + 6, cy + offset + 4, f"{value:.1f}", 9, "#334155"))
    parts.extend([
        '<rect x="430" y="119" width="12" height="12" rx="3" fill="#3267a8"/>', text(449, 130, "WER", 10, "#475569"),
        '<rect x="495" y="119" width="12" height="12" rx="3" fill="#50a99a"/>', text(514, 130, "CER", 10, "#475569"),
    ])

    parts.extend(panel_base(705, 92, "Semantic similarity", "Higher is better · cosine similarity"))
    draw_bar_panel(parts, 705, 92, [s["semantic"] for s in summaries], 1.05, [0, .25, .5, .75, 1], "#7968b4", "", lambda v: f"{v:.3f}")
    parts.extend(panel_base(25, 440, "English code-switch F1", "Higher is better · only 19 reference English words"))
    draw_bar_panel(parts, 25, 440, [s["cs_f1"] for s in summaries], 50, [0, 10, 20, 30, 40, 50], "#d68a42", "%", lambda v: f"{v:.1f}%")
    parts.extend(panel_base(705, 440, "Mean real-time factor", "Lower is faster · fusion sums both sequential models"))
    draw_bar_panel(parts, 705, 440, [s["rtf"] for s in summaries], 1.5, [0, .3, .6, .9, 1.2, 1.5], "#647f98", "", lambda v: f"{v:.3f}")
    parts.append(text(25, 797, "One Whisper+LoRA output contains a repetitive decoding loop (mgb3_000835); see PROJECT_STATUS.md.", 10, "#64748b"))
    parts.append("</svg>")

    svg = "\n".join(parts)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(svg, encoding="utf-8")
    print(f"Saved {OUT}")
    for s in summaries:
        print(f"{s['label']}: WER={s['wer']:.2f}% CER={s['cer']:.2f}% CS-F1={s['cs_f1']:.2f}% sim={s['semantic']:.3f} RTF={s['rtf']:.3f}")


if __name__ == "__main__":
    main()
