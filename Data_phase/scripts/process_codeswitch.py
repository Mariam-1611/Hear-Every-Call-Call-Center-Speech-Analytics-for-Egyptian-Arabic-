"""Create a processed CodeSwitch manifest and reversible quality reports.

The raw transcript is preserved. The ASR target is a derived view that removes
selected punctuation. Blank transcripts, English-only rows, and Arabic-containing
clips shorter than 0.5 seconds are excluded from the processed manifest and
recorded; extracted audio is retained. In-scope clips shorter than one second
are listed for review.
"""

import csv
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PHASE = PROJECT_ROOT / "Data_phase"
INTERIM_MANIFEST = DATA_PHASE / "data" / "interim" / "CodeSwitch" / "manifest.csv"
PROCESSED_DIR = DATA_PHASE / "data" / "processed" / "CodeSwitch"
PROCESSED_MANIFEST = PROCESSED_DIR / "manifest.csv"
REPORTS_DIR = DATA_PHASE / "reports"
DROPPED_REPORT = REPORTS_DIR / "codeswitch_dropped_records.csv"
SHORT_AUDIO_REVIEW = REPORTS_DIR / "codeswitch_short_audio_review.csv"
MIN_TRAINING_AUDIO_SEC = 0.5
SHORT_AUDIO_REVIEW_SEC = 1.0
NON_SPEECH_TAG_RE = re.compile(r"\[(?:NOISE|COUGH|HUM|LAUGHTER|HES)\]", re.IGNORECASE)
PUNCTUATION_FOR_ASR_RE = re.compile(r"[؟?,،]|\.{2,}|…+")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def normalize_transcript(text: str) -> str:
    """Collapse whitespace without changing the source transcript."""
    return " ".join(text.split())


def make_asr_transcript(text: str) -> str:
    """Create a punctuation-light target while preserving word boundaries."""
    return normalize_transcript(PUNCTUATION_FOR_ASR_RE.sub(" ", text))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if not INTERIM_MANIFEST.is_file():
        raise FileNotFoundError(f"Interim CodeSwitch manifest not found: {INTERIM_MANIFEST}")

    source_rows = load_rows(INTERIM_MANIFEST)
    if not source_rows:
        raise ValueError("Interim CodeSwitch manifest has no records")

    processed = []
    dropped = []
    short_audio = []
    for row in source_rows:
        original = row.get("transcript", "") or ""
        normalized = normalize_transcript(original)
        duration = float(row["audio_duration_sec"]) if row.get("audio_duration_sec") else None
        asr_transcript = make_asr_transcript(normalized)
        is_short_review = duration is not None and duration < SHORT_AUDIO_REVIEW_SEC
        is_too_short = duration is not None and duration < MIN_TRAINING_AUDIO_SEC

        if not normalized:
            dropped.append({
                "record_id": row["record_id"],
                "audio_path": row.get("audio_path", ""),
                "source_shard": row.get("source_shard", ""),
                "source_row_index": row.get("source_row_index", ""),
                "reason": "empty_transcript_no_supervised_target",
                "original_transcript": original,
            })
            continue

        has_arabic = str(row.get("has_arabic", "")).lower() == "true"
        has_latin = str(row.get("has_latin", "")).lower() == "true"
        if has_latin and not has_arabic:
            dropped.append({
                "record_id": row["record_id"],
                "audio_path": row.get("audio_path", ""),
                "source_shard": row.get("source_shard", ""),
                "source_row_index": row.get("source_row_index", ""),
                "reason": "english_only_outside_arabic_asr_scope",
                "original_transcript": original,
            })
            continue

        if is_too_short:
            dropped.append({
                "record_id": row["record_id"],
                "audio_path": row.get("audio_path", ""),
                "source_shard": row.get("source_shard", ""),
                "source_row_index": row.get("source_row_index", ""),
                "reason": "audio_duration_under_0_5_seconds",
                "original_transcript": original,
            })

        item = dict(row)
        item["normalized_transcript"] = normalized
        item["asr_transcript"] = asr_transcript
        item["has_non_speech_annotation"] = bool(NON_SPEECH_TAG_RE.search(original))
        item["source_group"] = ""  # Not supplied by the downloaded dataset.
        item["split"] = ""  # Deliberately blank until group metadata is recovered.
        item["short_audio_review"] = is_short_review

        if is_short_review:
            short_audio.append({
                "record_id": row["record_id"],
                "audio_path": row.get("audio_path", ""),
                "source_shard": row.get("source_shard", ""),
                "source_row_index": row.get("source_row_index", ""),
                "duration_sec": row["audio_duration_sec"],
                "transcript": original,
                "manual_review_label": "",
                "review_notes": "",
                "training_status": (
                    "excluded_from_processed_manifest_under_0_5_seconds"
                    if is_too_short
                    else "retained_pending_review_0_5_to_1_second"
                ),
            })

        if not is_too_short:
            processed.append(item)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fields = list(source_rows[0].keys()) + [
        "normalized_transcript",
        "asr_transcript",
        "has_non_speech_annotation",
        "source_group",
        "split",
        "short_audio_review",
    ]
    write_csv(PROCESSED_MANIFEST, processed, fields)
    write_csv(
        DROPPED_REPORT,
        dropped,
        ["record_id", "audio_path", "source_shard", "source_row_index", "reason", "original_transcript"],
    )
    write_csv(
        SHORT_AUDIO_REVIEW,
        short_audio,
        [
            "record_id",
            "audio_path",
            "source_shard",
            "source_row_index",
            "duration_sec",
            "transcript",
            "manual_review_label",
            "review_notes",
            "training_status",
        ],
    )

    print(f"Interim rows: {len(source_rows)}")
    print(f"Processed rows: {len(processed)}")
    empty_dropped = sum(row["reason"] == "empty_transcript_no_supervised_target" for row in dropped)
    short_dropped = sum(row["reason"] == "audio_duration_under_0_5_seconds" for row in dropped)
    english_only_dropped = sum(
        row["reason"] == "english_only_outside_arabic_asr_scope" for row in dropped
    )
    print(f"Rows excluded from processed manifest (audio retained): {len(dropped)}")
    print(f"  Empty transcripts: {empty_dropped}")
    print(f"  English-only rows: {english_only_dropped}")
    print(f"  Audio clips < {MIN_TRAINING_AUDIO_SEC}s: {short_dropped}")
    print(f"In-scope audio clips < {MIN_TRAINING_AUDIO_SEC}s excluded: {short_dropped}")
    print(f"In-scope audio clips < {SHORT_AUDIO_REVIEW_SEC}s queued for review: {len(short_audio)}")
    print(f"Processed manifest: {PROCESSED_MANIFEST}")
    print(f"Dropped records report: {DROPPED_REPORT}")
    print(f"Short-audio review list: {SHORT_AUDIO_REVIEW}")
    print("No train/validation/test split was created; source-group metadata is missing.")


if __name__ == "__main__":
    main()
