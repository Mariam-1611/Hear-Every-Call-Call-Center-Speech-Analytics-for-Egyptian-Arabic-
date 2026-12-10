# Code-switch dataset audit — local snapshot

Audit date: 2026-12-10. This is an inventory and data-quality review only. The dataset has not been normalized, split, or merged with MGB-3.

## Local files and schema

- Local path: `Data_phase/data/raw/CodeSwitch/`
- 50 Parquet shards in `data/`, totaling 3,935,498,534 bytes (3.67 GiB); shard metadata sums to 45,189 rows.
- Parquet fields: `audio` (nested `bytes` and `path`) and `transcript` (string). In the first shard, all 904 `audio.path` values are null; the schema contains no speaker, session, source-video, or source-dataset ID.
- A text-only scan of all shards found one blank transcript. It is in `train-00043-of-00050.parquet`, row 630; its audio is 1.55 seconds, mono, 16 kHz, PCM16. Review or exclude it before training.
- The Hugging Face card describes 45,189 clips and 34.1 hours (about 2.7 seconds per clip), with audio clips up to about 25 seconds. This local snapshot has only one `train` split; no validation or test manifest is included.

## Composition and quality risks

The dataset card says the collection combines EJUST custom recordings with about 12,480 examples from `MohamedRashad/arabic-english-code-switching`. It also says the public source retains its own license. The local Parquet schema does not preserve row-level source provenance, so we cannot reliably make source-disjoint splits or audit deduplication by origin from these files alone.

Before training, ask the dataset author for a row-level source/session identifier or recover source metadata from the upstream datasets. Do not randomly split adjacent utterance clips as independent examples: neighboring segments from the same conversation could leak between train and evaluation. Keep the existing MGB-3 test split untouched. Create a separate code-switch validation/test split by source group, and preserve English text and punctuation when normalizing Arabic.

The dataset card lists MIT for its custom portion but says the public source retains its own license. The upstream `MohamedRashad/arabic-english-code-switching` Hugging Face page currently lists GPL. Resolve provenance and terms before redistributing the combined Parquet or derived audio in a Docker image. A license tag on a mirror does not establish the rights for every source recording.

## Suggested next preprocessing steps

1. Obtain source/session metadata and confirm usage/redistribution terms for both portions.
2. Build a manifest with stable `record_id`, transcript, source, source group, audio path, sample rate, and duration.
3. Validate every audio payload, transcript, duration, sample rate, duplicates, and transcript/audio pairing; review the blank-transcript example.
4. Deduplicate with source-aware identifiers and exact/fuzzy transcript checks.
5. Create source-group-disjoint train/validation/test manifests. Keep MGB-3's existing test set as a separate external benchmark.
6. Train on the approved code-switch train split and report results separately on MGB-3 and the held-out code-switch test split before comparing any mixed-data run.

## Sources

- Dataset card: <https://huggingface.co/datasets/Seif-Eldeen-Sameh/asr_codeswitched_dataset>
- Upstream public source: <https://huggingface.co/datasets/MohamedRashad/arabic-english-code-switching>
