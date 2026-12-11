"""Validate extracted CodeSwitch WAV files and the extraction manifest."""

import csv
import argparse
from collections import Counter
from pathlib import Path
import wave


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PHASE = PROJECT_ROOT / "Data_phase"
OUTPUT_DIR = DATA_PHASE / "data" / "interim" / "CodeSwitch"
AUDIO_DIR = OUTPUT_DIR / "audio"
MANIFEST_PATH = OUTPUT_DIR / "manifest.csv"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Open every WAV header; the default checks all paths and samples 50 headers.",
    )
    args = parser.parse_args()

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    rows = load_rows(MANIFEST_PATH)
    required = {
        "record_id", "audio_path", "transcript", "source_shard",
        "source_row_index", "audio_duration_sec", "sample_rate", "channels",
        "sample_width_bytes", "audio_status",
    }
    if not rows:
        raise ValueError("CodeSwitch manifest has no rows")
    missing_columns = required - set(rows[0])
    if missing_columns:
        raise ValueError(f"Manifest missing columns: {sorted(missing_columns)}")

    problems = []
    ids = set()
    paths = set()
    sample_rates = Counter()
    channels = Counter()
    empty_transcripts = 0
    listed_paths = set()

    for line, row in enumerate(rows, start=2):
        rid = row["record_id"]
        relative = row["audio_path"]
        if rid in ids:
            problems.append(f"row {line} {rid}: duplicate record_id")
        ids.add(rid)
        if not row["transcript"].strip():
            empty_transcripts += 1
        if not relative:
            if row["audio_status"] == "valid":
                problems.append(f"row {line} {rid}: valid status but no audio path")
            continue
        if relative in paths:
            problems.append(f"row {line} {rid}: duplicate audio path")
        paths.add(relative)
        if row["audio_status"] != "valid":
            problems.append(f"row {line} {rid}: extraction status is {row['audio_status']}")
        listed_paths.add(relative)

    actual_files = {f"audio/{path.name}" for path in AUDIO_DIR.glob("*.wav")}
    missing = listed_paths - actual_files
    unlisted = actual_files - listed_paths
    problems.extend(f"manifest WAV missing: {relative}" for relative in sorted(missing)[:30])

    valid_rows = [row for row in rows if row["audio_path"] and row["audio_status"] == "valid"]
    if args.deep:
        selected_rows = valid_rows
    else:
        sample_count = min(50, len(valid_rows))
        if sample_count <= 1:
            indices = range(sample_count)
        else:
            indices = sorted({round(i * (len(valid_rows) - 1) / (sample_count - 1)) for i in range(sample_count)})
        selected_rows = [valid_rows[i] for i in indices]
    checked_headers = 0
    for row in selected_rows:
        wav_path = OUTPUT_DIR / row["audio_path"]
        try:
            with wave.open(str(wav_path), "rb") as wav:
                if wav.getnframes() <= 0 or wav.getframerate() <= 0:
                    raise ValueError("empty/invalid WAV")
                sample_rates[wav.getframerate()] += 1
                channels[wav.getnchannels()] += 1
                checked_headers += 1
        except Exception as error:
            problems.append(f"{row['record_id']}: unreadable WAV: {error}")

    print(f"Manifest rows: {len(rows)}")
    print(f"Unique record IDs: {len(ids)}")
    print(f"Audio files listed: {len(listed_paths)}")
    print(f"WAV headers checked: {checked_headers}{' (deep)' if args.deep else ' (50-file sample)'}")
    print(f"Sample-rate counts in checked files: {dict(sorted(sample_rates.items()))}")
    print(f"Channel counts in checked files: {dict(sorted(channels.items()))}")
    print(f"Missing WAV files: {len(missing)}")
    print(f"Empty transcripts (flagged for review): {empty_transcripts}")
    print(f"Unlisted WAV files: {len(unlisted)}")
    print(f"Issues: {len(problems)}")
    for problem in problems[:30]:
        print(f" - {problem}")
    if len(problems) > 30:
        print(f" ... plus {len(problems) - 30} additional issues")
    if unlisted:
        print("First unlisted files:", [p.name for p in sorted(unlisted)[:10]])

    if problems or unlisted:
        raise SystemExit("Review extraction issues before processing/splitting.")


if __name__ == "__main__":
    main()
