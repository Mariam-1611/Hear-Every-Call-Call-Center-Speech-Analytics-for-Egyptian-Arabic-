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

Four notebooks produce five model results. All five saved prediction files contain the same 131 test IDs and the same `normalized_no_ellipses` references.

| Model | Training on MGB-3 | WER | CER |
|---|---|---:|---:|
| Whisper Large-v3-Turbo (external code-switch checkpoint) | No; evaluated as-is | 44.58% | 21.10% |
| ArTST v2 + LoRA | Train split; selected by validation WER | 50.20% | 24.13% |
| ArTST v2 zero-shot on MGB-3 | No | 54.24% | 29.32% |
| Whisper-small + LoRA | Train split; selected by validation WER | 66.55% | 30.95% |
| Whisper-small zero-shot on MGB-3 | No | 76.95% | 45.76% |

Zero-shot here means no fine-tuning on this MGB-3 training split; the checkpoints were pretrained elsewhere. Both LoRA notebooks train on train, use validation for checkpoint selection, and evaluate on test. The source groups do not overlap across these splits.

### Interpretation limits

- The test references contain only 19 English words, so code-switch F1 has very little support and must be reported with that count.
- LoRA adapter files and base model checkpoints are local-only and are not committed or bundled in the saved-results Docker image. The external Whisper Large-v3-Turbo checkpoint is also cached locally but not bundled.
- The base checkpoints are cached on this laptop (approximately 0.58 GB ArTST, 0.90 GB Whisper-small, and 1.51 GB external Whisper Turbo), but are not copied into the Docker image. The test audio is about 0.86 GB.
- The saved results prove the evaluations were recorded, but not that each model can currently be reproduced from a clean offline image.

## 3. Error analysis

The analysis compares all 655 model/clip pairs (five models × 131 clips), using the saved normalized references and hypotheses. It records per-clip WER and substitution, deletion, and insertion counts.

- Full details: `Model_phase/reports/error_analysis_all_test.csv`
- Summary and recurring hard cases: `Model_phase/reports/error_analysis.md`
- Generator: `Model_phase/scripts/analyze_errors.py`
- Existing charts: `Model_phase/reports/figures/`

The report retains every test case. For a presentation, use a few representative hard cases and refer to the full table for the rest. Cases recurring across models include `mgb3_000425`, `mgb3_000870`, and `mgb3_000875`; manual listening is still needed before assigning a cause such as noise, accent, or transcript ambiguity.

## 4. Code-switch dataset status

The local `Seif-Eldeen-Sameh/asr_codeswitched_dataset` snapshot contains 50 Parquet shards, 45,189 rows, and about 3.67 GiB. A text-only scan found one blank transcript with a 1.55-second audio clip. The dataset has only a train split; its local schema does not include source/session IDs, so source-disjoint splitting and provenance-level deduplication cannot yet be verified. The Hugging Face card describes a mix of EJUST custom recordings and about 12,480 public-source clips. The card says the public source retains its own license; the upstream source page currently labels itself GPL. See [`Data_phase/docs/codeswitch_dataset_audit.md`](Data_phase/docs/codeswitch_dataset_audit.md) for findings and preprocessing steps. This dataset has not been processed or mixed with MGB-3.

## 5. Docker status

The current local image is an interim saved-results demo. Its default command prints the saved comparison, error-analysis summary, prediction examples, and chart names. It does not run ASR inference. The saved-results image does not include LoRA adapters, base checkpoints, or MGB-3 test audio.

The CPU requirement is unresolved. A recorded ArTST full-test run took about 6 minutes 51 seconds on an NVIDIA GeForce RTX 4050 Laptop GPU. A separate CPU pilot on three test clips with dynamic int8 quantization, one beam, and a 128-token limit achieved RTF 0.208; at that pilot speed the 53.73-minute test audio would take about 11.18 minutes. The pilot settings are already more aggressive than the saved evaluation configuration, so a faster implementation or an assignment-approved scope change is needed to meet five minutes.

### Remaining Docker work

1. Replace the saved-results command with an inference/evaluation runner and pin its complete runtime dependencies and model revisions.
2. Confirm allowed model/data redistribution, then include the required base model weights and test inputs (or get an approved alternative).
3. Meet the five-minute CPU limit with the required evaluation scope, and ensure the printed metrics match the documented configuration.
4. Pull and run the final image on a clean machine; then publish the private team-named repository with the `final` tag and add the instructor collaborators when their Docker IDs are available.

Build and run the interim image from the repository root:

```powershell
docker build -t hear-every-call:mgb3-candidate .
docker run --rm hear-every-call:mgb3-candidate
```

Do not publish this interim tag as the final submission. The final image still needs a reproducible inference runner, the required model assets and evaluation inputs, and a demonstrated CPU run under five minutes. After the code-switch data is processed and the models are retrained/re-evaluated, regenerate the metrics and error report, update this status report, and build a new final image.
