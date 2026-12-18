"""Copy the trained Whisper-turbo LoRA adapter into docker/staged_web/ before `docker build`.

Usage (repo root):  python docker/stage_web_assets.py [path/to/best_lora_adapter]
Default: newest Model_phase/checkpoints/whisper_large_v3_turbo_mgb3_lora_*/best_lora_adapter.
Fusion needs this adapter. Seamless is downloaded and INT8-quantized during the Docker build.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docker" / "staged_web" / "whisper_turbo_lora"

if len(sys.argv) > 1:
    src = Path(sys.argv[1])
else:
    found = sorted((ROOT / "Model_phase" / "checkpoints").glob("whisper_large_v3_turbo_mgb3_lora_*/best_lora_adapter"),
                   key=lambda p: p.stat().st_mtime)
    src = found[-1] if found else None

if DEST.exists():
    shutil.rmtree(DEST)
DEST.parent.mkdir(parents=True, exist_ok=True)
(DEST.parent / ".keep").write_text("")
if src and (src / "adapter_config.json").is_file():
    shutil.copytree(src, DEST)
    size = sum(f.stat().st_size for f in DEST.rglob("*") if f.is_file()) / 1e6
    print(f"Staged adapter from {src} ({size:.1f} MB)")
else:
    raise FileNotFoundError(f"Whisper LoRA adapter was not found: {src}")
