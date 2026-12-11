"""Stage MGB-3 test audio and trained LoRA adapters for Docker build.

Copies only the 131 MGB-3 test WAV files referenced by test_manifest.csv and
the two final LoRA adapter directories into docker/staged/ so the Docker build
context excludes raw/train/val audio and the 45k CodeSwitch dataset.
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "Data_phase" / "data" / "manifests" / "test_manifest.csv"
MGB3_INTERIM = REPO_ROOT / "Data_phase" / "data" / "interim" / "MGB-3"
STAGED_ROOT = REPO_ROOT / "docker" / "staged"

ADAPTERS = [
    ("artst_v2_mgb3_lora", "best_lora_adapter"),
    ("whisper_small_mgb3_lora", "best_lora_adapter"),
]


def main() -> None:
    if STAGED_ROOT.exists():
        shutil.rmtree(STAGED_ROOT)

    audio_dest_root = STAGED_ROOT / "test_audio"
    audio_dest_root.mkdir(parents=True, exist_ok=True)

    with MANIFEST_PATH.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    total_bytes = 0
    for row in rows:
        rel_path = Path(row["audio_path"])  # e.g. audio/mgb3_000415_....wav
        src = MGB3_INTERIM / rel_path
        if not src.is_file():
            raise FileNotFoundError(f"Missing test WAV: {src}")
        dst = audio_dest_root / rel_path.name
        shutil.copy2(src, dst)
        total_bytes += dst.stat().st_size

    ckpt_dest_root = STAGED_ROOT / "checkpoints"
    for model_dir, adapter_name in ADAPTERS:
        src_dir = REPO_ROOT / "Model_phase" / "checkpoints" / model_dir / adapter_name
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Missing LoRA adapter directory: {src_dir}")
        dst_dir = ckpt_dest_root / model_dir / adapter_name
        shutil.copytree(src_dir, dst_dir)
        for f in dst_dir.rglob("*"):
            if f.is_file():
                total_bytes += f.stat().st_size

    print(f"Staged {len(rows)} test WAVs and {len(ADAPTERS)} LoRA adapters into {STAGED_ROOT}")
    print(f"Total staged asset size: {total_bytes / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()
