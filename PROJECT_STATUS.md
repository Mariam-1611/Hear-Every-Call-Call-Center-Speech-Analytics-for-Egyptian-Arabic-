# Hear Every Call — Project Status

This report separates the current work into data preparation, ASR experiments, error analysis, and Docker packaging. The results below describe the current MGB-3 phase. The code-switch dataset has not yet been mixed into the training data or evaluated in these results.

## 1. MGB-3 data preparation

### Completed

- Downloaded and inspected the two MGB-3 Parquet shards: 1,159 audio/transcript records, about 921 MB of source data.
- Extracted 1,159 WAV files. Validation found all files readable, mono, and sampled at 16 kHz; each record has a transcript, with no unlisted WAV files or validation issues.
- Profiled duration at 2.94–30.08 seconds (median 25.98 seconds); transcript length is 38–594 characters (median 320).
- Recorded five manual transcript corrections and five exclusions for `غير واضح` annotations. Original transcripts are retained; the processed manifest has 1,154 records.
- Audited 30 records selected across ellipsis patterns: 29 were marked `punctuation_pause`, one `unintelligible_speech`. This small pattern-balanced sample is not a prevalence estimate for all 677 records with ellipses.
- Kept partial words and isolated letters as provided. `normalized_no_ellipses` removes `...` and `…` while leaving source text and audio unchanged. Record `mgb3_000065` remains included. The completeness concern for `mgb3_000958` is documented and unresolved.
- Created source-group-disjoint splits: train 921 (79.8%), validation 102 (8.8%), test 131 (11.4%). Groups are based on source filenames and are not verified speaker identities.

### Audio changes and known data limitations

- Audio has only been extracted and validated. No denoising, trimming, resampling, or augmentation was applied during data preparation.
- ASR evaluation code loads mono audio at 16 kHz and caps it at 30 seconds. One test clip is 30.08 seconds, so the last 0.08 seconds are omitted by the evaluation path.
- QwenCleo-ASR was piloted on one clip (`mgb3_000032`). It produced a full-clip transcript but missed the expected word «بتتقال». This single pilot was not used to edit references or select the final model.
- The raw WAV files remain local and are not included in Git or the current Docker image. Check redistribution terms before packaging audio in a Docker Hub image.
- The Hugging Face dataset page does not display a dataset license. The ArTST v2 model card states CC BY-NC 4.0; Whisper-small states Apache-2.0, and the external Whisper Large-v3-Turbo checkpoint states MIT. Confirm course and upstream terms before placing restricted assets in a registry image.

### Data artifacts

- Split manifests: `Data_phase/data/manifests/{train,val,test}_manifest.csv`
- Processed manifest: `Data_phase/data/processed/MGB-3/manifest.csv`
- Interim manifest and local audio: `Data_phase/data/interim/MGB-3/`
- Preparation scripts: `Data_phase/scripts/`
- Ellipsis review notes: `Data_phase/reports/mgb3_ellipsis_review.csv`

## 2. ASR model experiments on MGB-3

Four original notebooks produce the five baseline model results. Their saved prediction files contain the same 131 test IDs and the same `normalized_no_ellipses` references. The additional SeamlessM4T and Whisper Large-v3-Turbo fusion runs are summarized separately below.

| Model | Training on MGB-3 | WER | CER |
|---|---|---:|---:|
| Whisper Large-v3-Turbo (external code-switch checkpoint) | No; evaluated as-is | 44.58% | 21.10% |
| ArTST v2 + LoRA | Train split; selected by validation WER | 50.20% | 24.13% |
| ArTST v2 zero-shot on MGB-3 | No | 54.24% | 29.32% |
| Whisper-small + LoRA | Train split; selected by validation WER | 66.55% | 30.95% |
| Whisper-small zero-shot on MGB-3 | No | 76.95% | 45.76% |

Zero-shot here means no fine-tuning on this MGB-3 training split; the checkpoints were pretrained elsewhere. Both LoRA notebooks train on train, use validation for checkpoint selection, and evaluate on test. The source groups do not overlap across these splits.

### Additional SeamlessM4T / Whisper Large-v3-Turbo runs

Three new notebooks add a SeamlessM4T-v2-Large baseline, zero-shot N-best fusion with Whisper Large-v3-Turbo, and MGB-3 LoRA fine-tuning of the external Whisper checkpoint followed by fusion. All results below use the same 131 test IDs and `normalized_no_ellipses` references.

| Model | WER | CER | Code-switch F1 (`n=19`) | Semantic similarity | Mean RTF |
|---|---:|---:|---:|---:|---:|
| SeamlessM4T-v2-Large, zero-shot | 36.19% | 19.03% | 0.00% | 0.927 | 0.113 |
| Seamless + Whisper Large-v3-Turbo, zero-shot fusion | 39.03% | 20.51% | 34.78% | 0.913 | 0.261 |
| Whisper Large-v3-Turbo + LoRA | 39.75% | 17.54% | 37.04% | 0.920 | 1.154 |
| Seamless + Whisper Large-v3-Turbo + LoRA fusion | **35.59%** | **16.04%** | 37.04% | 0.921 | 1.266 |

![SeamlessM4T and Whisper fusion results on the MGB-3 test split](Model_phase/reports/figures/seamless_whisper_fusion_results.svg)

Regenerate this chart from the four prediction CSVs with `python Model_phase\scripts\plot_seamless_whisper_results.py`.

Whisper LoRA training completed five epochs and 290 optimizer steps. Validation WER selected checkpoint 232 at epoch 4 (36.95%); epoch 5 ended at 38.10%. The final adapter is local and ignored by Git. Fusion RTF is the sum of sequential Seamless and Whisper inference times. The test N-best cache initially lacked Seamless timing on test records; the CSV and both fusion notebooks now use the measured Seamless RTF from its result CSV, and the combined values above were recalculated.

One Whisper-LoRA hypothesis (`mgb3_000835`) is a decoding loop with 360 output tokens against a 57-token reference (per-record WER 607%). This is a recorded model failure, not a malformed CSV; inspect it separately before using the standalone model as a final ASR result. The fusion hypothesis for this record has 35.09% WER. Code-switch F1 values are based on only 19 English reference words.

New prediction exports: `asr_results_seamless_m4t_v2_large.csv`, `asr_results_seamless_whisper_fusion_zeroshot.csv`, `asr_results_whisper_large_v3_turbo_lora_clean.csv`, and `asr_results_seamless_whisper_fusion_lora_clean.csv`. Six matching N-best JSON caches cover the 131-record test and 102-record validation splits.

### Interpretation limits

- The test references contain only 19 English words, so code-switch F1 has very little support and must be reported with that count.
- LoRA adapter files and base model checkpoints are not committed to Git. The latest local Docker candidate bundles the ArTST and Whisper-small bases/adapters plus staged test audio; the external Whisper Large-v3-Turbo base and its new LoRA adapter are not bundled.
- The local Docker staging log reports 113.82 MB for 131 test WAVs and two LoRA adapters. The image also prefetches the ArTST and Whisper-small base checkpoints during the build. Raw MGB-3 audio remains outside Git.
- The saved results prove the evaluations were recorded, but not that each model can currently be reproduced from a clean offline image.

### Additional model pilots retained for audit

- Qwen3-ASR-0.6B was evaluated zero-shot on all 102 validation clips. The recorded result is WER 55.82%, CER 28.56%, code-switch F1 17.65% on 76 reference English words, and mean RTF 0.271 on CUDA. The projected 131-clip runtime was 878 seconds on that CUDA run, so it was not selected for the CPU Docker demo. Its metrics-only record remains at `Model_phase/reports/qwen3_asr_validation_pilot_metrics.csv`; the notebook and per-clip predictions were removed. This validation result is not a full-test comparison.
- Metro-ASR Small is not used for the MGB-3 comparison: its published model card lists MGB-3 among its training data, and split-level overlap with our test records is not established.

## 3. Augmentation experiment audit

The consolidated table is `Model_phase/reports/mgb3_model_comparison_all.csv`, generated by `python Model_phase/scripts/build_model_comparison_all.py`. It contains original 131-clip clean baselines, both archived `v1` and corrected `v2` train-augmentation LoRA runs, both inference-perturbation stress runs, a separate clean Whisper-small zero-shot rerun, the historical CTC row, and the 102-clip Qwen validation pilot. The builder verifies that all included full-test prediction exports contain the same 131 unique IDs.

Train-time augmentation was limited to the LoRA training datasets; validation and test use unmodified audio:

- **Archived v1 runs (`_train_augmented_v1.csv`):** fixed per-record `seed=idx` and included timing shift/speed crop-pad. Results degraded compared to the clean LoRA baselines: ArTST LoRA WER/CER `50.20%/24.13% -> 52.47%/25.14%` (best val WER `59.79% -> 60.39%`); Whisper-small LoRA `66.55%/30.95% -> 67.28%/32.21%` (best val WER `62.24% -> 63.27%`).
- **Corrected v2 runs (`_train_augmented_v2.csv`):** pitch shift (`[-1.5, +1.5]` semitones, p=0.25) and additive noise (`15–25 dB` SNR, p=0.65) with fresh deterministic draws per training fetch and no time-shift truncation. Both models outperformed `v1` and slightly improved over their clean LoRA baselines on clean test audio:
  - **ArTST v2 + LoRA (`v2`):** WER/CER `50.11% / 24.09%`, semantic similarity `0.869`, best val WER `60.40%` at epoch 3 (clean LoRA was `50.20% / 24.13%`, `0.865`), with code-switch F1 `0.00%` (`n=19`).
  - **Whisper-small + LoRA (`v2`):** WER/CER `65.47% / 30.67%`, semantic similarity `0.833`, best val WER `65.55%` at epoch 5 (clean LoRA was `66.55% / 30.95%`, `0.836`), trained with `bf16` precision.

The zero-shot notebooks named `*_inference_perturbation_stress.ipynb` apply augmentation at evaluation time to held-out clips. These are intentionally separated stress runs, not training augmentation. Their test WER is 77.07% (ArTST v2) and 87.06% (external Whisper Large-v3-Turbo). The clean test audio is used for the LoRA augmentation comparisons. `asr_results_whisper_small_zeroshot.csv` has been restored to the original baseline; the later clean rerun is preserved as `asr_results_whisper_small_zeroshot_clean_rerun.csv`.

The one-chart augmentation summary is `Model_phase/reports/figures/augmentation_experiment_results.svg`. The existing six-row clean full-test comparison stays available for Docker compatibility; use `mgb3_model_comparison_all.csv` to present all runs.

## 4. Error analysis

The analysis compares all 655 model/clip pairs (five models × 131 clips), using the saved normalized references and hypotheses. It records per-clip WER and substitution, deletion, and insertion counts.

- Full details: `Model_phase/reports/error_analysis_all_test.csv`
- Summary and recurring hard cases: `Model_phase/reports/error_analysis.md`
- Generator: `Model_phase/scripts/analyze_errors.py`
- Existing charts: `Model_phase/reports/figures/`

The report retains every test case. For a presentation, use a few representative hard cases and refer to the full table for the rest. Cases recurring across models include `mgb3_000425`, `mgb3_000870`, and `mgb3_000875`; manual listening is still needed before assigning a cause such as noise, accent, or transcript ambiguity.

## 5. Code-switch dataset status

The local `Seif-Eldeen-Sameh/asr_codeswitched_dataset` snapshot contains 50 Parquet shards, 45,189 rows, and about 3.67 GiB. The WAVs were extracted and validated with no missing or unlisted files; combined duration is 34.11 hours. The current processed manifest contains 44,987 Arabic-only or Arabic/English mixed rows. It excludes 123 English-only rows, 78 clips under 0.5 seconds, and one empty transcript; audio files are retained. The review CSV contains 3,288 in-scope clips between 0.5 and 1 second, pending manual review. The processed text keeps the raw transcript and adds an `asr_transcript` view that removes selected punctuation; explicit bracketed non-speech annotations have a separate flag.

Duplicate analysis found 632 exact full-transcript groups (2,532 rows; 1,900 extra copies after the first occurrence). Repeated short phrases can be legitimate, so transcript equality alone is not grounds to drop audio. Compare audio hashes and recover source/session provenance before splitting or removing duplicates. The current metadata does not establish source-disjoint splits. The Hugging Face card describes a mix of EJUST custom recordings and about 12,480 public-source clips; license/provenance review remains necessary. See [`Data_phase/docs/codeswitch_dataset_audit.md`](Data_phase/docs/codeswitch_dataset_audit.md) for audit findings and processing decisions.

### Proposed Phase 2: code-switch data and controlled MGB-3 merge

This phase is planned, not started. First finish listening review for the 3,288 short clips and investigate duplicate audio/provenance. Then create source-disjoint code-switch train/validation/test splits if reliable group IDs can be recovered. If not, document the leakage risk and avoid claiming a source-independent benchmark. Keep the existing MGB-3 test split fixed and untouched. Compare (1) MGB-3-only training with (2) MGB-3 train plus approved code-switch training data, selecting both on the same validation protocol and reporting results on the same held-out MGB-3 test. Also report the separate code-switch test only after its provenance and license are verified. Do not concatenate manifests and randomly split them: adjacent segments or duplicate audio could leak across partitions.

## 6. Docker status

The latest user-provided terminal log shows a successful rebuild of `mariam1611/dsai456-2627-hear-every-call:final` from the post-cleanup source. The staging script copied 131 MGB-3 test WAVs and two trained LoRA adapters (113.82 MB); Docker completed the cached build in 10.2 seconds. The default CPU run completed in 55.9 seconds on five clips (127.1 seconds of audio), with PyTorch `2.15.0+cpu`, seed 42, and no training at demo time. The image uses `python:3.11.11-slim-bookworm`, pinned packages from `docker/requirements.txt`, pre-cached ArTST v2 and Whisper-small checkpoints, and offline runtime flags. The documentation was updated after this run to record the result, so rebuild once more before pushing if the image must contain the latest README and PROJECT_STATUS.

**Scope limitation:** the default command performs live ASR evaluation on five deterministic test clips, then prints the saved 131-clip benchmark, training curves, and error analysis. It does not rerun ASR over all 131 clips. The optional `--full` path evaluates all 131 clips and is documented as exceeding five minutes. Therefore the default five-clip CPU demo is demonstrated under five minutes, but the full 131-clip live evaluation does not meet the five-minute requirement. The user-provided log confirms the rebuilt local image and successful CPU run; a Docker Hub push and clean-machine pull-and-run are still unverified.

The local image adds acoustic vocal-tone features and complaint analytics. These are heuristic audio/text signals; the MGB-3 clips do not have emotion labels, so they are demo analytics, not validated emotion-recognition results.

### Remaining Docker work

1. Confirm the required submission scope with the mentor: the default live evaluation currently covers five clips while the 131-clip metrics are precomputed.
2. Confirm the MGB-3 audio and checkpoint redistribution terms before pushing the image to a registry.
3. Pull the built tag on a clean machine and repeat the default CPU run; record its runtime and image digest.
4. Push to the required private team-named Docker Hub repository, then add the instructor collaborators when their Docker IDs are available.

Rebuild and run the current local candidate from the repository root:

```powershell
python docker\stage_docker_assets.py
docker build -t mariam1611/dsai456-2627-hear-every-call:final .
docker run --rm mariam1611/dsai456-2627-hear-every-call:final
```

The `final` tag is only a local candidate until the registry push and clean-machine verification are completed. After the code-switch data is processed and models are retrained/re-evaluated, regenerate the metrics and error report, update this status report, and rebuild the image if those artifacts are part of the submission.
