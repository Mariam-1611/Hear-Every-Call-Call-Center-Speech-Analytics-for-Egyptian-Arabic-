"""Extract CodeSwitch audio payloads and preserve transcript/source metadata.

This stage copies encoded WAV payloads without resampling, normalization, or
splitting. Stable record IDs are derived from Parquet shard and row position;
they are not speaker or source-session identifiers.
"""

import csv
import io
import re
import wave
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PHASE = PROJECT_ROOT / "Data_phase"
RAW_DIR = DATA_PHASE / "data" / "raw" / "CodeSwitch" / "data"
OUTPUT_DIR = DATA_PHASE / "data" / "interim" / "CodeSwitch"
AUDIO_DIR = OUTPUT_DIR / "audio"
MANIFEST_PATH = OUTPUT_DIR / "manifest.csv"
ISSUES_PATH = OUTPUT_DIR / "extraction_issues.csv"
BATCH_SIZE = 128
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")

MANIFEST_FIELDS = [
    "record_id",
    "audio_path",
    "transcript",
    "source_shard",
    "source_row_index",
    "source_audio_path",
    "audio_duration_sec",
    "sample_rate",
    "channels",
    "sample_width_bytes",
    "transcript_chars",
    "has_arabic",
    "has_latin",
    "empty_transcript",
    "audio_status",
]


def inspect_wav(payload: bytes) -> tuple[float, int, int, int]:
    with wave.open(io.BytesIO(payload), "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
        if frames <= 0 or rate <= 0:
            raise ValueError("WAV has no frames or an invalid sample rate")
        if wav.getcomptype() != "NONE":
            raise ValueError(f"Unsupported WAV compression: {wav.getcomptype()}")
        return frames / rate, rate, wav.getnchannels(), wav.getsampwidth()


def main() -> None:
    parquet_files = sorted(RAW_DIR.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No CodeSwitch Parquet shards under {RAW_DIR}")

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_tmp = MANIFEST_PATH.with_suffix(".csv.tmp")
    issues_tmp = ISSUES_PATH.with_suffix(".csv.tmp")
    totals = Counter()

    with manifest_tmp.open("w", newline="", encoding="utf-8-sig") as manifest_file, \
            issues_tmp.open("w", newline="", encoding="utf-8-sig") as issues_file:
        manifest_writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_FIELDS)
        issue_writer = csv.DictWriter(
            issues_file,
            fieldnames=["record_id", "source_shard", "source_row_index", "issue"],
        )
        manifest_writer.writeheader()
        issue_writer.writeheader()

        for shard_index, parquet_path in enumerate(parquet_files):
            shard_rows = 0
            parquet_file = pq.ParquetFile(parquet_path)
            for batch in parquet_file.iter_batches(
                batch_size=BATCH_SIZE,
                columns=["audio", "transcript"],
            ):
                audio_rows = batch.column("audio").to_pylist()
                transcripts = batch.column("transcript").to_pylist()
                for audio, transcript in zip(audio_rows, transcripts):
                    row_index = shard_rows
                    record_id = f"codeswitch_{shard_index:05d}_{row_index:06d}"
                    text = transcript if isinstance(transcript, str) else ""
                    payload = audio.get("bytes") if isinstance(audio, dict) else None
                    source_audio_path = (audio.get("path") or "") if isinstance(audio, dict) else ""
                    output_name = f"{record_id}.wav"
                    relative_audio_path = f"audio/{output_name}"
                    status = "valid"
                    duration = ""
                    sample_rate = channels = sample_width = ""

                    if not text.strip():
                        totals["empty_transcripts"] += 1
                        issue_writer.writerow({
                            "record_id": record_id,
                            "source_shard": parquet_path.name,
                            "source_row_index": row_index,
                            "issue": "empty_transcript",
                        })
                    if not payload:
                        status = "missing_audio"
                        totals["missing_audio"] += 1
                        issue_writer.writerow({
                            "record_id": record_id,
                            "source_shard": parquet_path.name,
                            "source_row_index": row_index,
                            "issue": "missing_audio_payload",
                        })
                        relative_audio_path = ""
                    else:
                        try:
                            duration, sample_rate, channels, sample_width = inspect_wav(payload)
                            (AUDIO_DIR / output_name).write_bytes(payload)
                            totals["audio_extracted"] += 1
                            totals[f"sample_rate_{sample_rate}"] += 1
                            totals[f"channels_{channels}"] += 1
                        except Exception as error:
                            status = "invalid_audio"
                            totals["invalid_audio"] += 1
                            relative_audio_path = ""
                            issue_writer.writerow({
                                "record_id": record_id,
                                "source_shard": parquet_path.name,
                                "source_row_index": row_index,
                                "issue": f"invalid_audio: {type(error).__name__}: {error}",
                            })

                    manifest_writer.writerow({
                        "record_id": record_id,
                        "audio_path": relative_audio_path,
                        "transcript": text,
                        "source_shard": parquet_path.name,
                        "source_row_index": row_index,
                        "source_audio_path": source_audio_path,
                        "audio_duration_sec": f"{duration:.6f}" if duration != "" else "",
                        "sample_rate": sample_rate,
                        "channels": channels,
                        "sample_width_bytes": sample_width,
                        "transcript_chars": len(text),
                        "has_arabic": bool(ARABIC_RE.search(text)),
                        "has_latin": bool(LATIN_RE.search(text)),
                        "empty_transcript": not bool(text.strip()),
                        "audio_status": status,
                    })
                    totals["rows"] += 1
                    shard_rows += 1
            print(f"Extracted {shard_rows} rows from {parquet_path.name}")

    manifest_tmp.replace(MANIFEST_PATH)
    issues_tmp.replace(ISSUES_PATH)
    print("\nExtraction summary:")
    for key in sorted(totals):
        print(f"{key}: {totals[key]}")
    print(f"Manifest: {MANIFEST_PATH}")
    print(f"Issues: {ISSUES_PATH}")


if __name__ == "__main__":
    main()
