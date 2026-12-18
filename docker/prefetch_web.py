"""Download, merge LoRA, and package INT8 CPU models for offline web inference.

Supports two modes controlled by --mode / ASR_BACKEND:
- "whisper": Whisper Large-v3-Turbo merged with the staged MGB-3 LoRA adapter,
             quantized to INT8 with Optimum Quanto (compact <5 GB submission image).
- "fusion" : Both Whisper-Turbo+LoRA INT8 and SeamlessM4T-v2-Large INT8 for
             sequential MBR fusion.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import torch
from optimum.quanto import freeze, qint8, quantization_map, quantize
from peft import PeftModel
from safetensors.torch import save_model
from transformers import (
    AutoProcessor,
    SeamlessM4Tv2ForSpeechToText,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

SEAMLESS_ID = "facebook/seamless-m4t-v2-large"
WHISPER_ID = "mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching"
ROOT = Path("/app/models")
SEAMLESS_DIR = ROOT / "seamless_int8"
WHISPER_DIR = ROOT / "whisper_turbo_int8"
LORA_DIR = Path(os.getenv("ASR_ADAPTER", "/app/models/whisper_turbo_lora"))


def save_quanto_int8(model: torch.nn.Module, processor, target_dir: Path) -> None:
    """Quantize Linear layers to INT8 and save weights, map, config, and generation_config."""
    target_dir.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(target_dir)
    quantize(model, weights=qint8)
    freeze(model)
    save_model(model, str(target_dir / "model.safetensors"), metadata={"format": "pt"})
    (target_dir / "quantization_map.json").write_text(
        json.dumps(quantization_map(model), indent=2), encoding="utf-8"
    )
    model.config.save_pretrained(target_dir)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(target_dir)


def package_whisper_int8() -> None:
    """Download Whisper Large-v3-Turbo, merge the MGB-3 LoRA adapter, and save INT8 weights."""
    if not (LORA_DIR / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Staged Whisper LoRA adapter not found at {LORA_DIR}")

    print(f"Downloading {WHISPER_ID}, merging MGB-3 LoRA, and quantizing to INT8...", flush=True)
    processor = WhisperProcessor.from_pretrained(WHISPER_ID, language="ar", task="transcribe")
    whisper = WhisperForConditionalGeneration.from_pretrained(
        WHISPER_ID, low_cpu_mem_usage=True, dtype=torch.float32
    )
    whisper = PeftModel.from_pretrained(whisper, str(LORA_DIR), local_files_only=True).merge_and_unload()
    whisper.generation_config.language = "ar"
    whisper.generation_config.task = "transcribe"
    whisper.generation_config.forced_decoder_ids = None
    whisper.eval()

    save_quanto_int8(whisper, processor, WHISPER_DIR)
    del whisper, processor
    gc.collect()
    print(f"Saved INT8 Whisper+LoRA to {WHISPER_DIR}", flush=True)


def package_seamless_int8() -> None:
    """Download SeamlessM4T-v2-Large and save INT8 weights with generation_config."""
    print(f"Downloading {SEAMLESS_ID} and creating CPU INT8 weights...", flush=True)
    processor = AutoProcessor.from_pretrained(SEAMLESS_ID)
    seamless = SeamlessM4Tv2ForSpeechToText.from_pretrained(
        SEAMLESS_ID, low_cpu_mem_usage=True, dtype=torch.float32
    ).eval()

    save_quanto_int8(seamless, processor, SEAMLESS_DIR)
    del seamless, processor
    gc.collect()
    print(f"Saved INT8 Seamless to {SEAMLESS_DIR}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prefetch and quantize ASR models for CPU web container.")
    parser.add_argument(
        "--mode",
        choices=("fusion", "whisper"),
        default=os.getenv("ASR_BACKEND", "fusion").strip().lower(),
    )
    args = parser.parse_args()

    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "4")))
    package_whisper_int8()
    if args.mode == "fusion":
        package_seamless_int8()
    else:
        print("Mode is 'whisper'; skipping SeamlessM4T-v2-Large download.", flush=True)


if __name__ == "__main__":
    main()
