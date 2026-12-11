"""Report exact duplicate full transcripts in a CodeSwitch manifest.

Comparison collapses whitespace only. It does not lowercase text, remove
punctuation, normalize Arabic spelling, or compare audio waveforms.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "Data_phase" / "data" / "processed" / "CodeSwitch" / "manifest.csv"
DEFAULT_REPORT = PROJECT_ROOT / "Data_phase" / "reports" / "codeswitch_duplicate_transcripts.csv"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def normalized_full_text(text: str) -> str:
    """Normalize whitespace only so full transcript equality is explicit."""
    return " ".join((text or "").split())


def write_report(path: Path, duplicate_groups: list[tuple[str, list[dict[str, str]]]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "duplicate_group_id",
        "copies_in_group",
        "record_id",
        "audio_duration_sec",
        "source_shard",
        "source_row_index",
        "audio_path",
        "duplicate_transcript",
    ]
    row_count = 0
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for group_index, (transcript, rows) in enumerate(duplicate_groups, start=1):
            for row in rows:
                writer.writerow({
                    "duplicate_group_id": f"dup_{group_index:04d}",
                    "copies_in_group": len(rows),
                    "record_id": row.get("record_id", ""),
                    "audio_duration_sec": row.get("audio_duration_sec", ""),
                    "source_shard": row.get("source_shard", ""),
                    "source_row_index": row.get("source_row_index", ""),
                    "audio_path": row.get("audio_path", ""),
                    "duplicate_transcript": transcript,
                })
                row_count += 1
    return row_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_MANIFEST, help="CSV manifest to inspect")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT, help="Detailed duplicate-row CSV")
    parser.add_argument("--top", type=int, default=20, help="Number of largest groups to print; use 0 for all")
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Manifest not found: {args.input}")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in load_rows(args.input):
        full_text = normalized_full_text(row.get("transcript", ""))
        if full_text:
            grouped[full_text].append(row)

    duplicates = [(text, rows) for text, rows in grouped.items() if len(rows) > 1]
    duplicates.sort(key=lambda item: (-len(item[1]), item[0]))
    repeated_rows = write_report(args.output, duplicates)
    excess_copies = sum(len(rows) - 1 for _, rows in duplicates)

    print(f"Manifest rows: {sum(len(rows) for rows in grouped.values())}")
    print(f"Exact duplicate full-transcript groups: {len(duplicates)}")
    print(f"Rows belonging to duplicate groups: {repeated_rows}")
    print(f"Extra repeated copies after the first occurrence: {excess_copies}")
    print(f"Detailed report: {args.output.resolve()}")

    visible = duplicates if args.top == 0 else duplicates[:max(args.top, 0)]
    if visible:
        print("\nLargest duplicate groups (full transcript text and record IDs):")
        for text, rows in visible:
            shown_ids = ", ".join(row.get("record_id", "") for row in rows[:10])
            remainder = len(rows) - min(len(rows), 10)
            if remainder:
                shown_ids += f", ... ({remainder} more in CSV)"
            print(f"\nCopies: {len(rows)} | Transcript: {text}\nIDs: {shown_ids}")


if __name__ == "__main__":
    main()
