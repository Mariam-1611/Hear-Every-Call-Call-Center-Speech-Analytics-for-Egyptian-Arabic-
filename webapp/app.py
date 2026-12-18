"""Hear Every Call - web app: upload/record a call -> Egyptian Arabic ASR -> call analytics.

Pipelines (configured via ASR_BACKEND env var at build/runtime):
  - "fusion" : audio -> 16 kHz mono -> <=20 s chunks -> SeamlessM4T INT8 + Whisper Large-v3-Turbo LoRA INT8
               N-best hypotheses -> validation-tuned minimum Bayes risk (MBR) fusion -> transcript
  - "whisper": audio -> 16 kHz mono -> <=20 s chunks -> Whisper Large-v3-Turbo LoRA INT8 -> transcript
  Both feed Model_phase/src/call_analytics.py (complaint category, text urgency, vocal tone,
  fused urgency, recommended agent reply).

Container rules: reads /data (optional), writes only /out and /tmp.
"""
from __future__ import annotations

import csv
import ctypes
import gc
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import streamlit as st

SR = 16000
CHUNK_SEC = 20.0
SEAMLESS_DIR = Path(os.getenv("SEAMLESS_MODEL_DIR", "/app/models/seamless_int8"))
WHISPER_DIR = Path(os.getenv("WHISPER_MODEL_DIR", "/app/models/whisper_turbo_int8"))
BACKEND = os.getenv("ASR_BACKEND", "fusion").strip().lower()
NUM_BEAMS = max(1, int(os.getenv("ASR_NUM_BEAMS", "2")))
NUM_RETURN_SEQUENCES = NUM_BEAMS if BACKEND == "fusion" else 1
WHISPER_WEIGHT = 0.65
DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}

ASSETS = Path(__file__).parent / "assets"
ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "Data_phase"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from Model_phase.src.call_analytics import analyze_call_analytics  # noqa: E402
from Data_phase.src.common.text_normalizer import normalize_text  # noqa: E402


# ----------------------------------------------------------------------------- output dir
def _out_dir() -> Path:
    out = Path(os.getenv("OUT_DIR", "/out"))
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    return out


# ----------------------------------------------------------------------------- audio
def load_audio(data: bytes | str) -> np.ndarray:
    src = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else str(data)
    wav, _ = librosa.load(src, sr=SR, mono=True, dtype=np.float32)
    return wav


def split_chunks(wav: np.ndarray) -> list[np.ndarray]:
    """<=20 s windows; each cut lands on the quietest 100 ms in the last 4 s of the window."""
    size, search, hop = int(CHUNK_SEC * SR), int(4 * SR), int(0.1 * SR)
    chunks, start = [], 0
    while start < len(wav):
        end = min(start + size, len(wav))
        if end < len(wav):
            lo = end - search
            seg = wav[lo:end]
            n = len(seg) // hop
            if n > 1:
                rms = np.sqrt((seg[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
                end = lo + int(np.argmin(rms)) * hop + hop // 2
        piece = wav[start:end]
        if len(piece) > SR // 2:  # skip <0.5 s tails
            chunks.append(piece)
        start = end
    return chunks or [wav]


def collapse_repeats(text: str, max_run: int = 3) -> str:
    """Guard against Whisper decoding loops (one such case exists in our test results)."""
    words = text.split()
    for n in (1, 2, 3, 4):
        out, i = [], 0
        while i < len(words):
            out.extend(words[i:i + n])
            run, j = 1, i + n
            while words[j:j + n] == words[i:i + n] and len(words[i:i + n]) == n:
                run += 1
                j += n
            if run > max_run:
                i = j
            else:
                out.extend(words[i + n:j])
                i = j
        words = out
    return " ".join(words)


# ----------------------------------------------------------------------------- model
def model_label() -> str:
    if BACKEND == "stub":
        return "stub (transcription disabled)"
    if BACKEND == "whisper":
        return "Whisper Large-v3-Turbo + MGB-3 LoRA (INT8 CPU)"
    return "SeamlessM4T-v2-Large INT8 + Whisper Large-v3-Turbo MGB-3 LoRA INT8 (MBR fusion)"


def _select_audio(data: bytes, name: str) -> None:
    """Replace the selected clip and invalidate any transcript for a different clip."""
    digest = hashlib.sha256(data).hexdigest()
    if digest != st.session_state.get("audio_digest"):
        st.session_state["audio"] = (data, name)
        st.session_state["audio_digest"] = digest
        st.session_state.pop("result", None)


_MODEL_LOCK = threading.RLock()
_ACTIVE_KIND = None
_ACTIVE_PROCESSOR = None
_ACTIVE_MODEL = None


def _release_active_model() -> None:
    global _ACTIVE_KIND, _ACTIVE_PROCESSOR, _ACTIVE_MODEL
    _ACTIVE_KIND = _ACTIVE_PROCESSOR = _ACTIVE_MODEL = None
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _load_quanto_model(model_cls, processor_loader, model_dir: Path):
    """Load an Optimum Quanto INT8 model onto CPU and restore tied weights + generation config."""
    import torch
    from optimum.quanto import requantize
    from safetensors.torch import load_file
    from transformers import AutoConfig, GenerationConfig

    if not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"Model weights missing: {model_dir / 'model.safetensors'}")

    processor = processor_loader(model_dir)
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    gen_cfg = None
    if (model_dir / "generation_config.json").is_file():
        gen_cfg = GenerationConfig.from_pretrained(model_dir, local_files_only=True)

    with torch.device("meta"):
        model = model_cls(config)
    state = load_file(str(model_dir / "model.safetensors"), device="cpu")
    quant_map = json.loads((model_dir / "quantization_map.json").read_text(encoding="utf-8"))
    requantize(model, state, quant_map, device=torch.device("cpu"))
    del state

    # Re-tie shared weights (e.g., Seamless shared.weight <-> text_decoder.embed_tokens.weight)
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    if gen_cfg is not None:
        model.generation_config = gen_cfg
    model.eval()
    return processor, model


def _load_backend(kind: str):
    """Keep only one large model resident at a time for the 8 GB RAM container limit."""
    global _ACTIVE_KIND, _ACTIVE_PROCESSOR, _ACTIVE_MODEL
    if BACKEND == "stub":
        return None, None
    if _ACTIVE_KIND == kind:
        return _ACTIVE_PROCESSOR, _ACTIVE_MODEL

    _release_active_model()
    import torch

    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "4")))
    if kind == "seamless":
        from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

        processor, model = _load_quanto_model(
            SeamlessM4Tv2ForSpeechToText,
            lambda d: AutoProcessor.from_pretrained(d, local_files_only=True),
            SEAMLESS_DIR,
        )
        if not getattr(model.generation_config, "text_decoder_lang_to_code_id", None):
            model.generation_config.text_decoder_lang_to_code_id = {
                tok.strip("_"): tid
                for tok, tid in processor.tokenizer.get_vocab().items()
                if tok.startswith("__") and tok.endswith("__")
            }
    elif kind == "whisper":
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        processor, model = _load_quanto_model(
            WhisperForConditionalGeneration,
            lambda d: WhisperProcessor.from_pretrained(d, language="ar", task="transcribe", local_files_only=True),
            WHISPER_DIR,
        )
        model.generation_config.language = "ar"
        model.generation_config.task = "transcribe"
        model.generation_config.forced_decoder_ids = None
    else:
        raise ValueError(f"Unknown ASR backend: {kind}")

    _ACTIVE_KIND, _ACTIVE_PROCESSOR, _ACTIVE_MODEL = kind, processor, model
    return processor, model


def _softmax_weights(scores: list[float]) -> list[float]:
    values = np.asarray(scores, dtype=np.float64)
    values -= np.max(values)
    exp = np.exp(values)
    return (exp / np.sum(exp)).tolist()


def _norm_baseline(text: str) -> str:
    text = normalize_text(text, remove_ellipses=True)
    return re.sub(r"\s+", " ", text.replace(".", " ")).strip()


def _word_edit_distance(a_words: list[str], b_words: list[str]) -> int:
    previous = list(range(len(b_words) + 1))
    for i, word_a in enumerate(a_words, 1):
        current = [i]
        for j, word_b in enumerate(b_words, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (word_a != word_b)))
        previous = current
    return previous[-1]


def fuse_mbr(whisper_nbest: list[dict], seamless_nbest: list[dict]) -> str:
    """Validation-selected MBR fusion, with Whisper candidate prior weight 0.65."""
    pool: dict[str, tuple[list[str], float]] = {}
    for nbest, model_weight in ((whisper_nbest, WHISPER_WEIGHT), (seamless_nbest, 1 - WHISPER_WEIGHT)):
        if not nbest:
            continue
        probs = _softmax_weights([float(item["score"]) for item in nbest])
        for item, prob in zip(nbest, probs):
            text = _norm_baseline(str(item["text"]))
            if not text:
                continue
            if text not in pool:
                pool[text] = (text.split(), model_weight * prob)
            else:
                words, mass = pool[text]
                pool[text] = (words, mass + model_weight * prob)
    if not pool:
        return ""
    best_text, best_risk = "", float("inf")
    for candidate, (candidate_words, _) in pool.items():
        risk = sum(mass * (_word_edit_distance(words, candidate_words) / max(len(words), 1))
                   for words, mass in pool.values())
        if risk < best_risk:
            best_text, best_risk = candidate, risk
    return best_text


def _rankwise_nbest(per_chunk: list[list[dict]]) -> list[dict]:
    n_seq = len(per_chunk[0]) if per_chunk else 0
    return [{
        "text": " ".join(chunk[rank]["text"] for chunk in per_chunk).strip(),
        "score": float(np.mean([chunk[rank]["score"] for chunk in per_chunk])),
    } for rank in range(n_seq)]


def _extract_scores(output) -> list[float]:
    raw_scores = getattr(output, "sequences_scores", None)
    if raw_scores is None:
        return [0.0] * len(output.sequences)
    return [float(s) for s in raw_scores.detach().float().cpu().tolist()]


def _seamless_nbest(chunks: list[np.ndarray], progress=None) -> list[dict]:
    if progress:
        progress.progress(0.01, text="Loading Seamless INT8 model...")
    processor, model = _load_backend("seamless")
    import torch

    results = []
    for index, piece in enumerate(chunks):
        try:
            inputs = processor(audio=piece, sampling_rate=SR, return_tensors="pt")
        except TypeError:
            inputs = processor(audios=piece, sampling_rate=SR, return_tensors="pt")
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                tgt_lang="arz",
                num_beams=NUM_BEAMS,
                num_return_sequences=NUM_RETURN_SEQUENCES,
                max_new_tokens=256,
                return_dict_in_generate=True,
                output_scores=(NUM_BEAMS > 1),
            )
        scores = _extract_scores(output)
        texts = [processor.decode(seq.tolist(), skip_special_tokens=True).strip() for seq in output.sequences]
        results.append([{"text": txt, "score": score} for txt, score in zip(texts, scores)])
        if progress:
            progress.progress(0.5 * (index + 1) / len(chunks), text=f"Seamless hypotheses {index + 1}/{len(chunks)}")
    return _rankwise_nbest(results)


def _whisper_nbest(chunks: list[np.ndarray], progress=None, single_backend: bool = False) -> list[dict]:
    start_frac = 0.01 if single_backend else 0.51
    span_frac = 0.99 if single_backend else 0.50
    base_frac = 0.0 if single_backend else 0.50
    if progress:
        progress.progress(start_frac, text="Loading Whisper + LoRA INT8 model...")
    processor, model = _load_backend("whisper")
    import torch

    results = []
    for index, piece in enumerate(chunks):
        feats = processor.feature_extractor(piece, sampling_rate=SR, return_tensors="pt").input_features
        with torch.inference_mode():
            output = model.generate(
                feats,
                num_beams=NUM_BEAMS,
                num_return_sequences=NUM_RETURN_SEQUENCES,
                max_new_tokens=400,
                return_dict_in_generate=True,
                output_scores=(NUM_BEAMS > 1),
            )
        scores = _extract_scores(output)
        texts = processor.batch_decode(output.sequences, skip_special_tokens=True)
        results.append([{"text": txt.strip(), "score": score} for txt, score in zip(texts, scores)])
        if progress:
            progress.progress(
                min(1.0, base_frac + span_frac * (index + 1) / len(chunks)),
                text=f"Whisper hypotheses {index + 1}/{len(chunks)}",
            )
    return _rankwise_nbest(results)


def transcribe(wav: np.ndarray, progress=None) -> tuple[str, float]:
    chunks, started = split_chunks(wav), time.perf_counter()
    if BACKEND == "stub":
        raise RuntimeError("ASR_BACKEND=stub is a UI placeholder. Set ASR_BACKEND=fusion or ASR_BACKEND=whisper.")

    with _MODEL_LOCK:
        try:
            if BACKEND == "whisper":
                whisper = _whisper_nbest(chunks, progress, single_backend=True)
                text = collapse_repeats(_norm_baseline(whisper[0]["text"])) if whisper else ""
                return text, time.perf_counter() - started
            if BACKEND == "fusion":
                seamless = _seamless_nbest(chunks, progress)
                _release_active_model()
                whisper = _whisper_nbest(chunks, progress, single_backend=False)
                return fuse_mbr(whisper, seamless), time.perf_counter() - started
            raise ValueError(f"Unsupported ASR_BACKEND={BACKEND!r}; expected 'fusion' or 'whisper'.")
        finally:
            if BACKEND == "fusion":
                # Keep RAM clean between calls when switching between the two large models
                _release_active_model()


# ----------------------------------------------------------------------------- persistence
def save_result(name: str, result: dict) -> None:
    try:
        out = _out_dir()
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        safe = re.sub(r"[^\w.-]+", "_", name)[:60]
        (out / "transcripts" / f"{ts}_{safe}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        log = out / "session_log.csv"
        new = not log.exists()
        with log.open("a", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["timestamp", "file", "audio_sec", "asr_sec", "category", "fused_urgency", "vocal_tone", "model"])
            w.writerow([ts, name, result["audio_sec"], result["asr_sec"], result["analytics"]["category"],
                        result["analytics"]["fused_urgency"], result["analytics"]["vocal_tone"], result["model"]])
    except Exception as exc:
        st.warning(f"Could not write to /out: {exc}")


# ----------------------------------------------------------------------------- results data
RESULTS = pd.DataFrame([
    ("Seamless + Whisper-Turbo + LoRA", "B", 35.59, 16.04, 37.04, 0.921, 1.266),
    ("SeamlessM4T v2 Large", "B", 36.19, 19.03, 0.00, 0.927, 0.113),
    ("Seamless + Whisper-Turbo (zero-shot fusion)", "B", 39.03, 20.51, 34.78, 0.913, 0.261),
    ("Whisper-Turbo + LoRA", "B", 39.75, 17.54, 37.04, 0.920, 1.154),
    ("Whisper Large-v3-Turbo (code-switch checkpoint)", "A", 44.58, 21.10, 38.46, 0.897, 0.083),
    ("ArTST v2 + LoRA", "A", 50.20, 24.13, 9.52, 0.865, 0.126),
    ("ArTST v2", "A", 54.24, 29.32, 16.00, 0.839, 0.117),
    ("Whisper-small + LoRA", "A", 66.55, 30.95, 0.00, 0.836, 0.122),
    ("Whisper-small (baseline)", "A", 76.95, 45.76, 0.00, 0.804, 0.150),
], columns=["Setup", "Stage", "WER %", "CER %", "Code-switch F1 %", "Semantic sim.", "RTF"])
HARD_CLIPS = ["mgb3_000425", "mgb3_000825", "mgb3_000870", "mgb3_000875"]
URG_ICON = {"high": "🔴 High", "medium": "🟠 Medium", "low": "🟢 Low"}


def rtl(text: str, size: str = "1.15rem") -> str:
    return f"<div dir='rtl' style='font-size:{size};line-height:1.9'>{text or '—'}</div>"


# ----------------------------------------------------------------------------- tab: analyze a call
def render_result(result: dict) -> None:
    a = result["analytics"]
    st.subheader("Transcript")
    st.markdown(rtl(result["transcript"]), unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Complaint category", a["category"], f"conf {a['confidence']}", height="stretch")
    c2.metric("Urgency (text + tone)", URG_ICON[a["fused_urgency"]], height="stretch")
    c3.metric("Vocal tone", a["vocal_tone"].replace("_", " "), height="stretch")
    c4.metric("Processing", f"{result['asr_sec']:.1f}s", f"{result['audio_sec']:.1f}s audio", delta_color="off", height="stretch")
    st.subheader("Recommended handling")
    st.write(a["solution"])
    st.markdown("🗣️ " + rtl(a["agent_script"], "1.1rem"), unsafe_allow_html=True)
    with st.expander("Acoustic details (heuristic prosody, not a trained emotion model)"):
        st.json({k: a[k] for k in ("arousal_score", "rms_db", "peak_rms_db", "dynamic_spike_db",
                                   "f0_median_hz", "f0_iqr_hz", "spectral_centroid_hz", "text_urgency")})
    st.download_button("Download result (JSON)", json.dumps(result, ensure_ascii=False, indent=2),
                       file_name="call_analysis.json", mime="application/json")


def tab_analyze() -> None:
    st.markdown("Upload or record a call. The app transcribes it, then finds the complaint category, "
                "urgency, vocal tone and a suggested agent reply.")
    samples = sorted(p for p in DATA_DIR.rglob("*") if p.suffix.lower() in AUDIO_EXT)[:200] if DATA_DIR.is_dir() else []
    t_up, t_rec, t_smp = st.tabs(["Upload audio", "Record", "Sample from /data"])
    with t_up:
        up = st.file_uploader("WAV / MP3 / M4A / FLAC / OGG", type=[e[1:] for e in AUDIO_EXT])
        if up and st.button("Use uploaded audio", key="use_uploaded_audio"):
            _select_audio(up.getvalue(), up.name)
    with t_rec:
        rec = st.audio_input("Record the call") if hasattr(st, "audio_input") else None
        if rec and st.button("Use this recording", key="use_recorded_audio"):
            _select_audio(rec.getvalue(), "recording.wav")
    with t_smp:
        if samples:
            pick = st.selectbox("Clip", samples, format_func=lambda p: str(p.relative_to(DATA_DIR)))
            if st.button("Load sample clip"):
                _select_audio(pick.read_bytes(), pick.name)
        else:
            st.info("No sample clips found in /data. Upload or record audio instead.")

    if "audio" not in st.session_state:
        st.info("Upload, record or load a clip, then press **Analyze call**.")
        return
    audio_bytes, name = st.session_state["audio"]
    audio_digest = st.session_state.get("audio_digest")
    st.write(f"Selected: **{name}**")
    st.audio(audio_bytes, alt=f"Selected call audio: {name}")
    if st.button("Analyze call", type="primary"):
        try:
            wav = load_audio(audio_bytes)
        except Exception as exc:
            st.error(f"Could not read this audio file: {exc}")
            return
        if len(wav) < SR // 2:
            st.error("Audio is shorter than 0.5 s.")
            return
        bar = st.progress(0.0, text="Transcribing...")
        try:
            transcript, asr_sec = transcribe(wav, bar)
        except Exception as exc:
            bar.empty()
            st.error(f"ASR inference failed ({BACKEND}): {exc}")
            st.exception(exc)
            return
        bar.empty()
        analytics = analyze_call_analytics(transcript, wav=wav, sr=SR)
        result = {"file": name, "audio_digest": audio_digest,
                  "audio_sec": round(len(wav) / SR, 2), "asr_sec": round(asr_sec, 2),
                  "model": model_label(), "transcript": transcript, "analytics": analytics}
        save_result(name, result)
        st.session_state["result"] = result
    if st.session_state.get("result", {}).get("audio_digest") == st.session_state.get("audio_digest"):
        render_result(st.session_state["result"])


# ----------------------------------------------------------------------------- tab: model comparison
def tab_models() -> None:
    st.markdown("We compared **nine ASR setups** on the same 131 held-out MGB-3 test clips: five base models, "
                "then data augmentation, then four setups with SeamlessM4T.")
    deployed = "Whisper-Turbo + LoRA" if BACKEND == "whisper" else "Seamless + Whisper-Turbo + LoRA"
    show = RESULTS.copy()
    show["Used in this app"] = np.where(show["Setup"] == deployed, "yes (INT8 CPU build)", "")
    st.dataframe(
        show,
        hide_index=True,
        width="stretch",
        alt="Benchmark table of all nine ASR setups on the 131 MGB-3 test clips",
        column_config={"WER %": st.column_config.ProgressColumn("WER % (lower is better)", min_value=0, max_value=100, format="%.2f")},
    )
    st.caption("WER = word error rate, CER = character error rate, RTF = compute seconds per second of audio on our "
               "RTX 4050 laptop GPU. Code-switch F1 is based on only 19 English words in the references.")
    k1, k2, k3 = st.columns(3)
    k1.metric("Best WER (fusion + LoRA)", "35.59%", "-41.4 pts vs Whisper-small", delta_color="inverse", height="stretch")
    k2.metric("Best single model per second", "SeamlessM4T v2", "36.19% WER, RTF 0.113", delta_color="off", height="stretch")
    k3.metric("Best English-word recovery", "Whisper-Turbo CS", "F1 38.46% (19 words)", delta_color="off", height="stretch")
    st.subheader("Stage A: the five base models")
    c1, c2 = st.columns(2)
    c1.image(str(ASSETS / "full_test_error_rates.png"), caption="WER and CER of the five base models",
             alt="Grouped bar chart of WER and CER across the five baseline ASR models")
    c2.image(str(ASSETS / "full_test_code_switch_f1.png"), caption="English-word code-switch F1",
             alt="Bar chart showing code-switch F1 across the five baseline ASR models")
    c1.image(str(ASSETS / "full_test_mean_rtf.png"), caption="Mean real-time factor",
             alt="Bar chart comparing inference speed (mean RTF) across the five baseline ASR models")
    c2.image(str(ASSETS / "artst_lora_training_history.png"), caption="ArTST v2 + LoRA training history",
             alt="Training and validation loss and validation WER curves across epochs for ArTST v2 LoRA")
    st.markdown("LoRA lowered WER by **10.4 points** for Whisper-small (76.95% to 66.55%) and **4.0 points** for ArTST v2 "
                "(54.24% to 50.20%). A better pretrained model (Whisper-Turbo, 44.58%) beat fine-tuning a small one.")
    st.subheader("Mentor feedback: data augmentation")
    st.image(str(ASSETS / "augmentation_experiment_results.png"),
             caption="Blue: clean baseline. Orange: augmentation v1 or perturbed test audio. Green: augmentation v2.",
             alt="Comparison of clean baseline, archived v1 augmentation, and corrected v2 augmentation WER and CER")
    st.markdown("Version 1 made both models slightly worse. Version 2 (pitch and noise, new draw each time) gave small gains "
                "(ArTST 50.20 to 50.11%, Whisper-small 66.55 to 65.47%). Perturbing the **test** audio raised WER to 77.07% (ArTST) "
                "and 87.06% (Whisper-Turbo): noisy calls are a real risk.")
    st.subheader("Stage B: four setups with SeamlessM4T")
    st.image(str(ASSETS / "seamless_whisper_fusion_results.png"), caption="Seamless and Whisper-Turbo on the MGB-3 test split",
             alt="Comparison of SeamlessM4T zero-shot, Whisper-Turbo LoRA, and MBR fusion WER, CER, and CS-F1")
    st.markdown(f"Active container mode: **`{BACKEND}`** (`num_beams={NUM_BEAMS}` INT8 CPU build). "
                "The GPU benchmark values above reflect the original FP16/BF16 GPU runs on 131 clips.")


# ----------------------------------------------------------------------------- tab: test-clip explorer
@st.cache_data
def load_preds() -> pd.DataFrame:
    return pd.read_csv(ASSETS / "test_predictions.csv", encoding="utf-8-sig").fillna("")


def tab_explorer() -> None:
    import jiwer

    st.markdown("Pick any of the 131 test clips and see what **every model** produced, next to the reference transcript. "
                "(These are saved outputs from our experiments; the audio itself is not bundled.)")
    df = load_preds()
    models = [c for c in df.columns if c not in ("record_id", "source_group", "reference")]
    only_hard = st.checkbox("Show only the clips that were hard for most models")
    ids = HARD_CLIPS if only_hard else df["record_id"].tolist()
    rid = st.selectbox("Test clip", ids, format_func=lambda r: f"{r}  ({df.loc[df.record_id == r, 'source_group'].iloc[0]})")
    row = df[df.record_id == rid].iloc[0]
    st.markdown("**Reference**")
    st.markdown(rtl(row["reference"], "1.05rem"), unsafe_allow_html=True)
    rows = []
    for m in models:
        hyp = str(row[m])
        rows.append({"Model": m, "Row WER %": round(jiwer.wer(row["reference"], hyp) * 100, 1) if hyp.strip() else 100.0, "Output": hyp})
    out = pd.DataFrame(rows).sort_values("Row WER %").reset_index(drop=True)
    st.dataframe(
        out,
        hide_index=True,
        width="stretch",
        alt=f"Per-model transcripts and WER for test clip {rid}",
        column_config={"Output": st.column_config.TextColumn(width="large")},
    )
    st.caption("A row WER above 100% means the model inserted more words than the reference has (for example a repetition loop).")


# ----------------------------------------------------------------------------- tab: complaint dashboard
@st.cache_data
def load_demo_complaints() -> pd.DataFrame:
    df = pd.read_csv(ASSETS / "complaints_demo.csv", encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"])
    return df


def tab_dashboard() -> None:
    from Model_phase.src.call_analytics import SOLUTIONS

    st.markdown("From transcript to action: how often each complaint comes up, which ones are urgent, and what the agent should say.")
    st.warning("Demo data: MGB-3 is TV speech with no call dates, so this dashboard uses **300 demo call texts with simulated dates**. "
               "With real call logs, the real dates go in directly.")
    df = load_demo_complaints()
    n, days = len(df), max((df["date"].max() - df["date"].min()).days + 1, 1)
    cat = df.groupby("category").size().rename("Calls").reset_index().sort_values("Calls", ascending=False)
    cat["Probability %"] = (cat["Calls"] / n * 100).round(1)
    cat["Avg per day"] = (cat["Calls"] / days).round(2)
    cat["Avg per month"] = (cat["Calls"] / (days / 30.44)).round(1)
    cat["Avg per year"] = (cat["Calls"] / (days / 365.25)).round(0)
    cat["Recurring (>=10%)"] = np.where(cat["Probability %"] >= 10, "🔁 yes", "")
    c1, c2 = st.columns([3, 2])
    c1.dataframe(cat, hide_index=True, width="stretch", alt="Complaint category frequency and average rate summary")
    c2.bar_chart(cat.set_index("category")["Calls"], horizontal=True, alt="Horizontal bar chart of demo complaint counts by category")
    c3, c4 = st.columns(2)
    c3.markdown("**Urgency**")
    c3.bar_chart(df["urgency"].value_counts().reindex(["high", "medium", "low"]).fillna(0),
                 alt="Bar chart of demo call counts by urgency level")
    c4.markdown("**Calls per month**")
    monthly = df.groupby([df["date"].dt.to_period("M").astype(str), "category"]).size().unstack(fill_value=0)
    c4.line_chart(monthly, alt="Monthly complaint volume trend across categories")
    st.subheader("Suggested handling per category")
    pick = st.selectbox("Category", list(SOLUTIONS.keys()))
    sol, script = SOLUTIONS[pick]
    st.write(sol)
    st.markdown("🗣️ " + rtl(script, "1.1rem"), unsafe_allow_html=True)


# ----------------------------------------------------------------------------- tab: data and method
def tab_about() -> None:
    st.markdown("""
**Pipeline:** call audio → 16 kHz mono, split into chunks of at most 20 s → INT8 CPU ASR (`Seamless + Whisper-Turbo LoRA MBR` or `Whisper-Turbo LoRA`) → transcript → heuristic complaint category,
urgency and vocal tone → recommended agent reply.
""")
    st.subheader("Data: MGB-3 (Egyptian Arabic broadcast speech)")
    st.dataframe(pd.DataFrame([
        ("Clips", "1,159 downloaded, 1,154 kept after manual review (about 8 hours)"),
        ("Audio", "All files mono, 16 kHz, 2.94 to 30.08 s (median 25.98 s); no denoising, trimming or resampling"),
        ("Transcript review", "10 clips marked unclear: 5 corrected, 5 removed. 30 of 677 '...' marks audited: 29 were pauses"),
        ("Normalization", "One shared normalizer for references and all model outputs (digits, diacritics, Alef forms, symbols, English lowercase)"),
        ("Splits", "Train 921 / validation 102 / test 131, split by source program so no program appears in two splits"),
    ], columns=["Item", "What we did"]), hide_index=True, width="stretch",
                 alt="Summary table of MGB-3 dataset preparation and split counts")
    st.bar_chart(pd.DataFrame({"Clips": [921, 102, 131]}, index=["Train", "Validation", "Test"]),
                 alt="MGB-3 train, validation, and test clip counts")
    st.subheader("Limits")
    st.markdown("""
- The test references contain only **19 English words**, so code-switch F1 has little support.
- MGB-3 is broadcast speech; phone audio is noisier, so real call WER will likely be higher.
- Complaint category and vocal tone are **heuristics** (keywords and prosody), not trained classifiers, because the data has no complaint or emotion labels.
- Next step: train on MGB-3 plus a 34-hour Arabic-English code-switch dataset and test on the same untouched MGB-3 test set.
""")


# ----------------------------------------------------------------------------- main
def main() -> None:
    st.set_page_config(page_title="Hear Every Call", page_icon="📞", layout="wide")
    st.title("📞 Hear Every Call")
    st.caption("Call-center speech analytics for Egyptian Arabic · DSAI 456 · Zewail City")
    with st.sidebar:
        st.markdown("### Hear Every Call")
        st.markdown("Mariam Mohamed Goda  \nBassant Osame Youssif  \nAlhabib Ahmed")
        st.markdown(f"**ASR model in this app**\n\n{model_label()}")
        if BACKEND == "whisper":
            st.markdown("Runs offline on CPU using merged Whisper Large-v3-Turbo + MGB-3 LoRA (INT8).")
        else:
            st.markdown("Runs offline on CPU using INT8 Seamless and merged Whisper-Turbo LoRA sequentially.")
    t1, t2, t3, t4, t5 = st.tabs(["📞 Analyze a call", "📊 Model comparison", "🔎 Test-clip explorer",
                                  "🧭 Complaint dashboard", "📚 Data and method"])
    with t1:
        tab_analyze()
    with t2:
        tab_models()
    with t3:
        tab_explorer()
    with t4:
        tab_dashboard()
    with t5:
        tab_about()


main()
