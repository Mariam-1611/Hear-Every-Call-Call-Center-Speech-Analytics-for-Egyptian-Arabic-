"""Offline CPU demo & verification runner for Hear Every Call (Egyptian Arabic ASR).

Loads saved trained LoRA models (ArTST v2 + LoRA and Whisper-small + LoRA),
runs deterministic CPU evaluation on MGB-3 test clips (< 5 minutes by default),
performs acoustic vocal tone + complaint analytics, and prints the full
131-clip benchmark comparison, training curves, and error analysis summary.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import jiwer
import librosa
import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import (
    SpeechT5ForSpeechToText,
    SpeechT5Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEED = 42
SR = 16000
MAX_AUDIO_SEC = 30.0
DEFAULT_DEMO_CLIPS = 5

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PHASE = REPO_ROOT / "Data_phase"
MODEL_PHASE = REPO_ROOT / "Model_phase"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(DATA_PHASE) not in sys.path:
    sys.path.insert(0, str(DATA_PHASE))

from Model_phase.src.call_analytics import analyze_call_analytics  # noqa: E402
from src.common.text_normalizer import normalize_text  # noqa: E402

TRAINING_HISTORY = {
    "ArTST v2 + LoRA (MBZUAI/artst_asr_v2)": {
        "config": "r=16, alpha=32, dropout=0.05, target=[q_proj, v_proj], trainable=1,179,648 (0.7742%), lr=1e-4, eff_bs=16, early_stop_patience=2",
        "selected_epoch": 2,
        "epochs": [
            {"epoch": 1, "train_loss": 11.9784, "val_loss": 0.5229, "val_wer_pct": 62.95},
            {"epoch": 2, "train_loss": 9.8529, "val_loss": 0.4555, "val_wer_pct": 59.79},
            {"epoch": 3, "train_loss": 9.1284, "val_loss": 0.4340, "val_wer_pct": 61.43},
            {"epoch": 4, "train_loss": 9.3504, "val_loss": 0.4248, "val_wer_pct": 62.52},
        ],
    },
    "Whisper-small + LoRA (openai/whisper-small)": {
        "config": "r=16, alpha=32, dropout=0.05, target=[q_proj, v_proj], lr=1e-4, eff_bs=16, early_stop_patience=2",
        "selected_epoch": 5,
        "epochs": [
            {"epoch": 1, "train_loss": 7.9291, "val_loss": 0.9548, "val_wer_pct": 80.90},
            {"epoch": 2, "train_loss": 6.9537, "val_loss": 0.8683, "val_wer_pct": 70.42},
            {"epoch": 3, "train_loss": 6.1657, "val_loss": 0.8447, "val_wer_pct": 65.77},
            {"epoch": 4, "train_loss": 6.3025, "val_loss": 0.8331, "val_wer_pct": 64.27},
            {"epoch": 5, "train_loss": 5.6651, "val_loss": 0.8303, "val_wer_pct": 62.24},
        ],
    },
}


def set_deterministic(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def norm_baseline(text: str) -> str:
    cleaned = normalize_text(text, remove_ellipses=True)
    return re.sub(r"\s+", " ", cleaned.replace(".", " ")).strip()


def english_words(text: str) -> list[str]:
    return [w for w in text.split() if re.fullmatch(r"[a-z0-9']+", w) and not w.isdigit()]


def code_switch_f1(refs: list[str], hyps: list[str]) -> tuple[float, float, float, int]:
    tp = n_hyp = n_ref = 0
    for ref, hyp in zip(refs, hyps):
        rc, hc = Counter(english_words(ref)), Counter(english_words(hyp))
        tp += sum((rc & hc).values())
        n_ref += sum(rc.values())
        n_hyp += sum(hc.values())
    precision = tp / n_hyp if n_hyp else 0.0
    recall = tp / n_ref if n_ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1, n_ref


def maybe_quantize_int8(model: torch.nn.Module) -> tuple[torch.nn.Module, str]:
    """Apply dynamic int8 quantization on CPU when a backend engine is available."""
    engines = [e for e in getattr(torch.backends.quantized, "supported_engines", []) if e != "none"]
    if not engines:
        return model, "fp32-cpu"
    try:
        qmodel = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        return qmodel.eval(), f"int8-cpu ({torch.backends.quantized.engine})"
    except Exception:
        return model, "fp32-cpu"


def load_test_subset(n_clips: int | None) -> pd.DataFrame:
    manifest_path = DATA_PHASE / "data" / "manifests" / "test_manifest.csv"
    audio_root = DATA_PHASE / "data" / "interim" / "MGB-3"
    df = pd.read_csv(manifest_path, encoding="utf-8-sig")
    df["audio"] = df["audio_path"].map(lambda p: str(audio_root / p))

    missing = df["audio"].map(lambda p: not Path(p).is_file())
    if missing.any():
        raise FileNotFoundError(f"Missing {int(missing.sum())} test WAV files under {audio_root}")

    if n_clips is None or n_clips >= len(df):
        return df.reset_index(drop=True)

    # Deterministic selection: include English code-switch clips + representative Arabic clips
    has_en = df["normalized_no_ellipses"].astype(str).str.contains(r"[a-z]", regex=True)
    en_df = df[has_en]
    ar_df = df[~has_en]

    n_en = min(len(en_df), max(1, n_clips // 2))
    n_ar = n_clips - n_en
    selected = pd.concat(
        [
            en_df.sample(n=n_en, random_state=SEED),
            ar_df.sample(n=n_ar, random_state=SEED),
        ],
        ignore_index=True,
    )
    return selected.sort_values("record_id").reset_index(drop=True)


def load_audio_clip(path: str) -> np.ndarray:
    wav, _ = librosa.load(path, sr=SR, mono=True, dtype=np.float32)
    return np.asarray(wav[: int(MAX_AUDIO_SEC * SR)], dtype=np.float32)


def evaluate_artst_lora(df: pd.DataFrame) -> tuple[dict, list[dict]]:
    base_id = "MBZUAI/artst_asr_v2"
    adapter_dir = MODEL_PHASE / "checkpoints" / "artst_v2_mgb3_lora" / "best_lora_adapter"

    processor = SpeechT5Processor.from_pretrained(base_id, local_files_only=True)
    base_model = SpeechT5ForSpeechToText.from_pretrained(base_id, local_files_only=True)
    merged = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload().eval()
    model, precision_mode = maybe_quantize_int8(merged)

    refs = df["normalized_no_ellipses"].astype(str).tolist()
    hyps, rtf_list, clip_records = [], [], []

    with torch.inference_mode():
        for row, wav_path in zip(df.itertuples(index=False), df["audio"]):
            wav = load_audio_clip(wav_path)
            dur = len(wav) / SR
            inputs = processor(audio=wav, sampling_rate=SR, return_tensors="pt", padding=True)

            t0 = time.perf_counter()
            pred_ids = model.generate(
                input_values=inputs["input_values"],
                attention_mask=inputs["attention_mask"],
                num_beams=1,
                max_length=160,
            )
            elapsed = time.perf_counter() - t0
            rtf_list.append(elapsed / dur)

            hyp_raw = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
            hyp_norm = norm_baseline(hyp_raw)
            hyps.append(hyp_norm)

            analytics = analyze_call_analytics(hyp_raw, wav=wav, sr=SR)
            clip_records.append({
                "record_id": row.record_id,
                "duration_sec": round(dur, 2),
                "ref": row.normalized_no_ellipses,
                "hyp": hyp_norm,
                "row_wer_pct": round(jiwer.wer(str(row.normalized_no_ellipses), hyp_norm) * 100, 2),
                **analytics,
            })

    p, r, f1, n_en = code_switch_f1(refs, hyps)
    summary = {
        "model": f"ArTST v2 + LoRA [{precision_mode}]",
        "clips": len(df),
        "wer_pct": round(jiwer.wer(refs, hyps) * 100, 2),
        "cer_pct": round(jiwer.cer(refs, hyps) * 100, 2),
        "cs_f1_pct": round(f1 * 100, 2),
        "n_en_words": n_en,
        "mean_rtf": round(float(np.mean(rtf_list)), 3),
    }
    return summary, clip_records


def evaluate_whisper_lora(df: pd.DataFrame) -> tuple[dict, list[str]]:
    base_id = "openai/whisper-small"
    adapter_dir = MODEL_PHASE / "checkpoints" / "whisper_small_mgb3_lora" / "best_lora_adapter"

    processor = WhisperProcessor.from_pretrained(base_id, language="ar", task="transcribe", local_files_only=True)
    base_model = WhisperForConditionalGeneration.from_pretrained(base_id, local_files_only=True)
    base_model.generation_config.language = "ar"
    base_model.generation_config.task = "transcribe"
    base_model.generation_config.forced_decoder_ids = None
    base_model.generation_config.max_length = None

    merged = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload().eval()
    model, precision_mode = maybe_quantize_int8(merged)

    refs = df["normalized_no_ellipses"].astype(str).tolist()
    hyps, rtf_list = [], []

    with torch.inference_mode():
        for wav_path in df["audio"]:
            wav = load_audio_clip(wav_path)
            dur = len(wav) / SR
            features = processor.feature_extractor(
                wav, sampling_rate=SR, return_tensors="pt"
            ).input_features

            t0 = time.perf_counter()
            pred_ids = model.generate(features, num_beams=1, max_new_tokens=160)
            elapsed = time.perf_counter() - t0
            rtf_list.append(elapsed / dur)

            hyp_raw = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
            hyps.append(norm_baseline(hyp_raw))

    p, r, f1, n_en = code_switch_f1(refs, hyps)
    summary = {
        "model": f"Whisper-small + LoRA [{precision_mode}]",
        "clips": len(df),
        "wer_pct": round(jiwer.wer(refs, hyps) * 100, 2),
        "cer_pct": round(jiwer.cer(refs, hyps) * 100, 2),
        "cs_f1_pct": round(f1 * 100, 2),
        "n_en_words": n_en,
        "mean_rtf": round(float(np.mean(rtf_list)), 3),
    }
    return summary, hyps


def read_csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def print_banner(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hear Every Call — CPU Evaluation & Analytics Demo")
    parser.add_argument("--clips", type=int, default=DEFAULT_DEMO_CLIPS, help="Number of deterministic test clips for live CPU evaluation (default: 5)")
    parser.add_argument("--full", action="store_true", help="Evaluate all 131 MGB-3 test clips on CPU (exceeds 5 min)")
    args = parser.parse_args()

    set_deterministic(SEED)
    n_clips = None if args.full else args.clips
    t_start = time.perf_counter()

    print_banner("HEAR EVERY CALL — EGYPTIAN ARABIC CALL ANALYTICS (OFFLINE CPU VERIFICATION)")
    print(f"Device: CPU only | PyTorch: {torch.__version__} | Seed: {SEED}")
    print("Training at demo time: DISABLED (loading saved LoRA adapters + cached base weights)")

    eval_df = load_test_subset(n_clips)
    total_audio_sec = float(sum(len(load_audio_clip(p)) / SR for p in eval_df["audio"]))
    print(f"Selected test clips: {len(eval_df)} / 131 ({total_audio_sec:.1f}s audio): {list(eval_df['record_id'])}")

    print_banner("1) LIVE CPU MODEL LOADING & EVALUATION (SAVED LORA WEIGHTS)")
    artst_summary, clip_records = evaluate_artst_lora(eval_df)
    whisper_summary, whisper_hyps = evaluate_whisper_lora(eval_df)

    live_df = pd.DataFrame([artst_summary, whisper_summary])
    print(live_df.to_string(index=False))

    print_banner("2) LIVE ACOUSTIC VOCAL TONE & CALL-CENTER ANALYTICS (CPU PROSODY + TEXT)")
    print("Note: MGB-3 contains TV/interview clips without emotion labels; vocal_tone reflects measured waveform energy/pitch.")
    for idx, rec in enumerate(clip_records):
        print(f"\n[{rec['record_id']}] dur={rec['duration_sec']}s | WER(ArTST-LoRA)={rec['row_wer_pct']}%")
        print(f"  Vocal Tone   : {rec['vocal_tone']} ({rec['tone_ar']}) | arousal={rec['arousal_score']} | rms={rec['rms_db']} dBFS | spike={rec['dynamic_spike_db']} dB | pitch_med={rec['f0_median_hz']} Hz")
        print(f"  Complaint    : category={rec['category']} (conf={rec['confidence']}) | text_urgency={rec['text_urgency']} -> fused_urgency={rec['fused_urgency']}")
        print(f"  REF          : {rec['ref'][:140]}")
        print(f"  ArTST+LoRA   : {rec['hyp'][:140]}")
        print(f"  Whisper+LoRA : {whisper_hyps[idx][:140]}")

    print_banner("3) FULL 131-CLIP MGB-3 BENCHMARK (RECORDED GPU/FULL-BEAM EVALUATION)")
    full_comp_path = MODEL_PHASE / "reports" / "mgb3_model_comparison_full_test.csv"
    comp_rows = read_csv_rows(full_comp_path)
    print(pd.DataFrame(comp_rows).to_string(index=False))

    print_banner("4) TRAINING CURVES (SAVED EPOCH TRAJECTORIES & CHARTS)")
    for model_name, info in TRAINING_HISTORY.items():
        print(f"\n{model_name}")
        print(f"  Hyperparameters : {info['config']}")
        print(f"  Selected Epoch  : Epoch {info['selected_epoch']} (lowest validation WER)")
        print(pd.DataFrame(info["epochs"]).to_string(index=False))

    figures_dir = MODEL_PHASE / "reports" / "figures"
    print("\nSaved SVG figures:")
    for fig in sorted(figures_dir.glob("*.svg")):
        print(f"  - {fig}")

    print_banner("5) ERROR ANALYSIS SUMMARY (ALL 131 CLIPS x 5 MODELS)")
    print((MODEL_PHASE / "reports" / "error_analysis.md").read_text(encoding="utf-8"))

    elapsed_total = time.perf_counter() - t_start
    print_banner(f"DEMO COMPLETED IN {elapsed_total:.1f} SECONDS ON CPU (LIMIT: 300s)")


if __name__ == "__main__":
    main()
