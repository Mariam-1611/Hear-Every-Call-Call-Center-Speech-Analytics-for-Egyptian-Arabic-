# Code-switch dataset audit — local snapshot

Audit date: 2026-12-11. Audio extraction and format validation are complete. The dataset has not been split or merged with MGB-3.

## Local files and schema

- Local path: `Data_phase/data/raw/CodeSwitch/`
- 50 Parquet shards in `data/`, totaling 3,935,498,534 bytes (3.67 GiB); shard metadata sums to 45,189 rows.
- Parquet fields: `audio` (nested `bytes` and `path`) and `transcript` (string). All 45,189 extracted `source_audio_path` values are empty; the schema contains no speaker, session, source-video, or source-dataset ID.
- Extracted 45,189 WAV payloads unchanged into `Data_phase/data/interim/CodeSwitch/audio/`. Every payload parsed as mono 16 kHz audio during extraction; the extracted set has no missing or unlisted files.
- The interim manifest preserves original transcript, shard/row position, stable synthetic record ID, source-path field, audio metadata, and Arabic/Latin presence flags. The synthetic IDs identify rows only; they do not identify speakers or source sessions.
- A scan found one blank transcript: `codeswitch_00043_000630` (`train-00043-of-00050.parquet`, row 630); its audio is 1.55 seconds, mono, 16 kHz, PCM16. It is excluded from the processed training manifest and recorded in a dropped-records report; the extracted WAV remains intact.
- The currently generated processed manifest has 45,103 rows. It reflects the earlier policy: blank transcripts and all clips under 0.5 seconds were excluded; WAVs were retained. It still includes English-only rows.
- The processing script has since been updated, but has not been rerun. It will retain Arabic-only and Arabic/English rows, exclude English-only rows, and exclude Arabic-containing clips under 0.5 seconds from the processed manifest while retaining their WAVs. Based on the current interim manifest, the refreshed output is expected to contain 44,987 rows (one blank transcript, 123 English-only rows, and 78 in-scope clips under 0.5 seconds excluded).
- The refreshed short-audio review report will contain 3,366 in-scope clips under 1 second: 78 Arabic-containing clips under 0.5 seconds marked excluded, and 3,288 from 0.5 to under 1 second retained pending review. These are based on current manifest duration/script counts and will be confirmed by the next processing run. The full corpus has 3,421 clips under 1 second, 18,254 under 2 seconds, and 127 over 20 seconds.
- The processing script now preserves `transcript` and `normalized_transcript`, and adds a derived `asr_transcript` that replaces Arabic/English question marks, Arabic/English commas, and repeated periods/ellipsis with spaces. This is a proposed ASR target view; it does not overwrite the raw text. A `has_non_speech_annotation` flag marks explicit bracket tags (`[NOISE]`, `[COUGH]`, `[HUM]`, `[LAUGHTER]`, `[HES]`) only; ordinary words are not automatically classified as noise.
- The refreshed review CSV includes blank `manual_review_label` and `review_notes` columns for listening-based decisions. No listening review has been done yet. Rerun `process_codeswitch.py` to regenerate the processed manifest and reports. No train/validation/test split is created by this step.
- Duration totals 34.11 hours, ranging 0.021–24.94 seconds (median 2.2 seconds). Transcript length is 0–395 characters (median 31).
- Whitespace-only normalization changed spacing in 2,943 rows; no other character-level normalization was applied.
- An exact full-transcript duplicate scan of the current 44,987-row processed manifest (collapse whitespace only; preserve punctuation and spelling) found 632 duplicate transcript groups covering 2,532 rows, with 1,900 extra occurrences after the first in each group. All 2,532 WAVs in these repeated-text groups were compared using a SHA-256 hash of their PCM audio frames and WAV format metadata; no exact audio-waveform duplicates were found. This does not rule out near-duplicate audio, and repeated text is not automatically removed.
- The Hugging Face card describes 45,189 clips and 34.1 hours (about 2.7 seconds per clip). This local snapshot has only one `train` split; no validation or test manifest is included.

## Composition and quality risks

The dataset card says the collection combines EJUST custom recordings with about 12,480 examples from `MohamedRashad/arabic-english-code-switching`. It also says the public source retains its own license. The local Parquet schema does not preserve row-level source provenance, so we cannot reliably make source-disjoint splits or audit deduplication by origin from these files alone. A text scan found 12,074 records containing both Arabic and Latin characters, 32,991 Arabic-only records, and 123 Latin-only records; these are script counts, not a language-quality judgment.

Before training, ask the dataset author for a row-level source/session identifier or recover source metadata from the upstream datasets. Do not randomly split adjacent utterance clips as independent examples: neighboring segments from the same conversation could leak between train and evaluation. Keep the existing MGB-3 test split untouched. Create a separate code-switch validation/test split by source group. For the ASR target, use the derived punctuation-light field consistently for training and evaluation; retain the source transcript unchanged. ArzEn documents `..` as a disfluency marker, so the raw transcript must remain available even when the derived target removes it.

The dataset card lists MIT for its custom portion but says the public source retains its own license. The upstream `MohamedRashad/arabic-english-code-switching` Hugging Face page currently lists GPL. Resolve provenance and terms before redistributing the combined Parquet or derived audio in a Docker image. A license tag on a mirror does not establish the rights for every source recording.

## Suggested next preprocessing steps

1. Obtain source/session metadata and confirm usage/redistribution terms for both portions.
2. Run the updated processing script to retain Arabic-only and mixed Arabic/English rows, exclude English-only and blank-transcript rows plus in-scope clips under 0.5 seconds from the processed manifest while keeping their audio; review all in-scope clips under 1 second in the generated review report.
3. Recover source metadata or obtain row-level source/session IDs, then deduplicate with source-aware identifiers and exact/fuzzy audio/transcript checks.
4. Create source-group-disjoint train/validation/test manifests. Keep MGB-3's existing test set as a separate external benchmark.
5. Train on the approved code-switch train split and report results separately on MGB-3 and the held-out code-switch test split before comparing any mixed-data run.

## Generated local outputs

- Extraction: `Data_phase/scripts/extract_codeswitch.py`
- Extraction validation: `Data_phase/scripts/validate_codeswitch.py` (checks all paths and 50 evenly sampled WAV headers by default; `--deep` checks every header)
- Conservative transcript processing: `Data_phase/scripts/process_codeswitch.py`
- Exact full-transcript duplicate report: `Data_phase/scripts/find_codeswitch_transcript_duplicates.py`
- Duplicate rows CSV: `Data_phase/reports/codeswitch_duplicate_transcripts.csv`
- Interim manifest/audio: `Data_phase/data/interim/CodeSwitch/`
- Processed manifest: `Data_phase/data/processed/CodeSwitch/manifest.csv`
- Empty transcript report: `Data_phase/reports/codeswitch_dropped_records.csv`
- Very-short audio review list: `Data_phase/reports/codeswitch_short_audio_review.csv`

## Sources

- Dataset card: <https://huggingface.co/datasets/Seif-Eldeen-Sameh/asr_codeswitched_dataset>
- Upstream public source: <https://huggingface.co/datasets/MohamedRashad/arabic-english-code-switching>
- ArzEn-ST transcription conventions (including `..` disfluency marks): <https://aclanthology.org/2022.wanlp-1.12.pdf>
