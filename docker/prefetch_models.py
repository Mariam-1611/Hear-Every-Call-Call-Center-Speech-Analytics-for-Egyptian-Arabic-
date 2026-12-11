"""Pre-download base Hugging Face checkpoints into HF_HOME during docker build.

This allows the final Docker container to load saved base + LoRA weights
completely offline at runtime (`HF_HUB_OFFLINE=1`).
"""
from __future__ import annotations

from transformers import (
    SpeechT5ForSpeechToText,
    SpeechT5Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)


def main() -> None:
    print("Prefetching MBZUAI/artst_asr_v2 ...")
    SpeechT5Processor.from_pretrained("MBZUAI/artst_asr_v2")
    SpeechT5ForSpeechToText.from_pretrained("MBZUAI/artst_asr_v2")

    print("Prefetching openai/whisper-small ...")
    WhisperProcessor.from_pretrained("openai/whisper-small", language="ar", task="transcribe")
    WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

    print("Base checkpoints cached successfully.")


if __name__ == "__main__":
    main()
