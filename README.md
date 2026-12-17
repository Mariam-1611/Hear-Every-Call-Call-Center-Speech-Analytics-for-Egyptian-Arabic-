# Hear Every Call — Speech Analytics for Egyptian Arabic

This repository contains the data preparation and ASR model evaluation phases for the Egyptian Arabic speech analytics project. Run commands below from the repository root unless a step says otherwise.

See [`PROJECT_STATUS.md`](PROJECT_STATUS.md) for the staged progress report, including MGB-3 preprocessing decisions and open issues, the consolidated model results and augmentation audit, the complete error analysis, and Docker readiness.

### Code-switch data preparation (in progress)

The current local snapshot is **not split or merged with MGB-3**. To extract and prepare it in the active project environment, run from the repository root:

```powershell
python Data_phase\scripts\extract_codeswitch.py
python Data_phase\scripts\validate_codeswitch.py
python Data_phase\scripts\process_codeswitch.py
```

The CodeSwitch processing script preserves the raw transcript and creates a punctuation-light `asr_transcript` view (Arabic/English question marks and commas plus repeated dots/ellipsis are replaced with spaces). It flags explicit bracketed non-speech tags without rewriting the transcript. The current processed manifest has 44,987 Arabic-only or Arabic/English mixed rows: 123 English-only rows, 78 clips shorter than 0.5 seconds, and one empty transcript were excluded while audio files were retained. Another 3,288 in-scope clips between 0.5 and 1 second are retained pending manual review. Do not create train/validation/test splits or merge this dataset into MGB-3 yet: source/session IDs are missing, so leakage across adjacent segments cannot be ruled out. See [`Data_phase/docs/codeswitch_dataset_audit.md`](Data_phase/docs/codeswitch_dataset_audit.md) for the audit and proposed Phase 2 gates.

## Repository layout

- `Data_phase/`: MGB-3 download, inspection, extraction, validation, transcript review, normalization, and split generation.
- `Model_phase/`: ArTST v2 and Whisper experiments, prediction outputs, saved comparison records, and complaint-analysis reports.
- `Data_phase/data/`: dataset storage. Raw Parquet files, extracted WAV audio, and processed audio remain local; the current train/validation/test manifest CSVs are tracked in Git and contain transcript text.

## 1. Data phase — MGB-3

This phase contains reusable data-preparation scripts, documentation, and the Conda environment file. The folder skeleton is tracked in Git using `.gitkeep` placeholders. Raw dataset files, extracted audio, processed audio, and generated reports remain local and are ignored by Git. The current train/validation/test manifest CSVs are tracked in Git and include transcripts.

### Repository project structure

```text
.
├── README.md
├── Dockerfile                # Offline CPU inference demo image
├── .dockerignore             # Excludes local datasets and notebook clutter
├── docker/
│   ├── demo.py               # Prints saved metrics and error-analysis summary
│   └── README.md             # Docker build/run and current readiness limits
├── Data_phase/
│   ├── configs/             # Dataset and pipeline configuration
│   ├── data/
│   │   ├── manifests/       # Train, validation, and test manifests
│   │   ├── raw/             # Original downloads (local only)
│   │   ├── interim/         # Extracted and validated audio (local only)
│   │   └── processed/       # Model-ready data (local only)
│   ├── docs/                # Data notes and decisions
│   ├── notebooks/           # Data exploration notebooks
│   ├── reports/             # Data quality and review reports
│   ├── scripts/             # Dataset preparation commands
│   └── src/                 # Dataset adapters and shared utilities
└── Model_phase/
    ├── notebooks/           # Baselines, LoRA training, and separately labeled augmentation runs
    ├── outputs/
    │   └── predictions/     # Per-model ASR predictions
    ├── scripts/            # Error analysis and consolidated model comparison builder
    ├── reports/
    │   ├── figures/         # Full-test, training, augmentation, and smoke-run charts
    │   ├── *.csv            # Master comparison, error, and complaint reports
    │   └── error_analysis.md # Word error counts and recurring hard cases
    └── checkpoints/         # Local model adapters and checkpoints (ignored)
```

## Docker submission & offline CPU demo

The latest supplied log shows a successful rebuild of `mariam1611/dsai456-2627-hear-every-call:final`; its default CPU run completed in 55.9 seconds on five test clips. The README/status text has since been updated with that run, so rebuild once more before pushing to include the latest docs. The default command live-evaluates five selected test clips; the 131-clip benchmark it prints is precomputed. Stage the 131 MGB-3 test WAVs and trained LoRA adapters, then rebuild and run from the repository root:

```powershell
python docker\stage_docker_assets.py
docker build -t mariam1611/dsai456-2627-hear-every-call:final .
docker run --rm mariam1611/dsai456-2627-hear-every-call:final
```

With fixed `SEED = 42` and pinned dependencies (`torch==2.15.0` CPU + `docker/requirements.txt`), the default command loads cached base checkpoints and trained LoRA adapters (`ArTST v2 + LoRA` and `Whisper-small + LoRA`) **offline with no training**, evaluates 5 representative MGB-3 test clips, and prints saved 131-clip benchmark scores, LoRA training curves, acoustic vocal-tone/complaint analytics, and error analysis. The latest supplied run completed in 55.9 seconds. `python /app/docker/demo.py --full` requests live evaluation on all 131 clips and takes longer than five minutes. The clean-machine pull/run and Docker Hub push remain unverified. See [`docker/README.md`](docker/README.md) for the requirement-by-requirement status.

Data phase folders in more detail:

```text
Data_phase/
├── configs/                 # Dataset and pipeline configuration
├── data/
│   ├── manifests/           # Dataset manifests and indexes
│   ├── raw/                 # Original downloaded datasets (local only)
│   ├── interim/             # Extracted/validated working data (local only)
│   └── processed/           # Final model-ready data (local only)
├── docs/                    # Data notes and decisions
├── notebooks/               # Exploration notebooks
├── reports/                 # Generated reports (local CSVs ignored)
├── scripts/                 # Command-line preparation scripts
└── src/
    ├── adapters/            # Dataset-specific loading/adaptation code
    └── common/              # Shared utilities
```

The `.gitkeep` files preserve empty folders when teammates clone the repository. Running the data scripts does **not** create this entire skeleton; it creates or fills only the data/output folders it needs.

### 1. Get the project

For a first-time setup, you must have access to the private GitHub repository, then run these commands in PowerShell:

```powershell
git clone https://github.com/Mariam-1611/Hear-Every-Call-Call-Center-Speech-Analytics-for-Egyptian-Arabic-.git
Set-Location "Hear-Every-Call-Call-Center-Speech-Analytics-for-Egyptian-Arabic-"
```

If you already cloned the repository, update your copy from its root:

```powershell
git pull origin main
```

### 2. Create and activate the Conda environment

Run these commands from the project root, the folder containing `Data_phase`:

```powershell
conda env create --file Data_phase\environment.yml
conda activate egyptian_asr_data
```

The environment file uses the portable Conda environment name `egyptian_asr_data`; it does not depend on a specific drive or computer. If the environment already exists and the YAML file has changed, update it with:

```powershell
conda env update --file Data_phase\environment.yml
```

Check that the main libraries import correctly:

```powershell
python -c "import datasets, huggingface_hub, pyarrow, numpy, pandas, scipy, matplotlib, librosa, soundfile, sklearn, jiwer; print('Data phase environment ready')"
```

In VS Code, select the `egyptian_asr_data` Python interpreter using **Python: Select Interpreter**.

#### Windows Device Guard fallback

If Conda blocks an executable while creating the complete environment, create the Python environment first and install the packages in two batches:

```powershell
conda create --name egyptian_asr_data python=3.11 --yes
conda install --name egyptian_asr_data --override-channels --channel conda-forge datasets huggingface_hub pyarrow numpy pandas scipy matplotlib jupyterlab ipykernel jiwer --yes
conda install --name egyptian_asr_data --override-channels --channel conda-forge librosa pysoundfile scikit-learn --yes
conda activate egyptian_asr_data
```

### 3. Download MGB-3 data locally

The dataset is not included in Git. Download it from Hugging Face into the ignored raw-data folder. Run this from the project root:

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='MightyStudent/Egyptian-ASR-MGB-3', repo_type='dataset', local_dir='Data_phase/data/raw/MGB-3')"
```

The download is about 921 MB. You only need to download it once per computer. Do not add the raw data, extracted WAVs, manifest, or generated CSV reports to Git.

### 4. Run the preparation scripts

Run all commands from the project root (the parent folder of `Data_phase`). Run them in this order:

```powershell
python Data_phase\scripts\inspect_dataset.py --data-dir "Data_phase\data\raw\MGB-3" --text-column sentence
python Data_phase\scripts\inspect_audio_storage.py
python Data_phase\scripts\extract_mgb3.py
python Data_phase\scripts\validate_mgb3.py
python Data_phase\scripts\profile_mgb3.py
python Data_phase\scripts\review_mgb3.py
```

The scripts extract embedded WAV audio and pair it with the original sentence in a local manifest. Validation and profiling only inspect the extracted files; they do not alter the audio or transcript. The review script creates reports for manual review; it does not decide which records to remove or how to normalize transcripts.

### Local data and generated files

- Raw downloads: `Data_phase/data/raw/`
- Extracted/interim audio and manifest: `Data_phase/data/interim/`
- Processed outputs: `Data_phase/data/processed/`
- Generated CSV reports: `Data_phase/reports/`

The `.gitkeep` placeholders in data folders are tracked, but their dataset contents are ignored. Keep the original data and transcripts unchanged; document any later preprocessing decisions before creating a normalized dataset.

### 5. Normalize transcripts and generate model-ready splits

After reviewing the reports, run the normalization and dataset splitting pipeline:

```powershell
# 1. Verify normalization rules against test samples
python Data_phase\scripts\test_normalizer.py

# 2. Apply record-specific review decisions and create transcript variants
python Data_phase\scripts\process_mgb3.py

# 3. Generate source-disjoint splits (Train / Val / Test)
python Data_phase\scripts\create_splits.py
```

#### Preprocessing decisions:
- **Manual marker decisions**: `configs/mgb3_manual_decisions.csv` records the reviewed outcome for each of the 10 marker candidates. Five transcripts are corrected by replacing the annotation with the words heard; five records (including the uncertain one) are excluded from the clean ASR manifest. Original transcripts remain unchanged, and exclusions are logged to `reports/mgb3_dropped_records.csv`. The processing script validates that each current marker candidate has an explicit decision; it does not drop records by substring alone.
- **Transcript variants**: The processed manifest preserves `raw_transcript` and `reviewed_transcript`. For the first ASR baseline, use `normalized_no_ellipses`, which removes `...` and `…` in the derived text while retaining `ة` and `ى`. `normalized_conservative` retains ellipses, while `normalized_aggressive` also maps `ة -> ه` and `ى -> ي`; keep these alternatives for comparison. Raw text and audio are unchanged.
- **Ellipsis decision**: A deterministic, pattern-balanced 30-record sample was reviewed (seed 42): 29 records were categorized as `punctuation_pause` and one as `unintelligible_speech`. This small stratified sample is an audit, not an estimate of the rate across all 677 records. Remove ellipsis marks from the selected normalized text only; preserve source text, audio, and any partial-word fragments as supplied. Do not complete fragments with ASR guesses or drop a record only because it contains a fragment. `mgb3_000958` was noted as having speech absent from its supplied transcript; it remains unchanged and is a documented transcript limitation. The processing script preserves existing review categories and notes when reports are regenerated.
- **Arabic-English code-switching**: All Latin characters (`a-z`) were preserved in lowercase to support Egyptian call center vocabulary.
- **Arabic orthographic normalization**: All variants unify Alef forms and remove diacritics/Tatweel. The conservative and no-ellipsis variants retain `ة` and `ى`; the aggressive comparison variant maps `ة -> ه` and `ى -> ي`. Do not select the aggressive forms as final until their effect is measured.
- **Source-group split**: `GroupShuffleSplit` keeps records sharing a filename-derived source ID (such as `comedy_78`) in one partition. The proportions are approximate because groups have different sizes. These IDs identify source recordings/programs; they are not verified speaker IDs, so the split must not be described as speaker-independent. Each split manifest includes a `source_group` column and is saved to `data/manifests/`.

## 2. Model phase

This phase evaluates ASR models on the local MGB-3 test split and demonstrates a downstream complaint-analysis workflow. The original ArTST/Whisper baselines and augmentation runs are summarized below; new SeamlessM4T-v2 and Whisper Large-v3-Turbo LoRA fusion runs are reported separately. A consolidated catalog of the original baselines, augmentation runs, stress tests, and validation-only Qwen pilot is maintained at [`Model_phase/reports/mgb3_model_comparison_all.csv`](Model_phase/reports/mgb3_model_comparison_all.csv). Regenerate it with `python Model_phase\scripts\build_model_comparison_all.py`.

### Layout

- `notebooks/`: model evaluation and fine-tuning notebooks. The five original MGB-3 test results come from the ArTST/Whisper baseline notebooks; three additional SeamlessM4T/Whisper fusion notebooks produce four more full-test result tables. Qwen3-ASR was evaluated zero-shot on the full validation split; its metrics-only record is retained at `reports/qwen3_asr_validation_pilot_metrics.csv`, while its notebook and per-clip predictions were removed. This validation result is not part of the full-test comparison.
- `outputs/predictions/`: ASR prediction tables, one file per model.
- `reports/`: downstream complaint reports.
- `reports/figures/`: model comparison and training figures.

### Current result scope

- `outputs/predictions/asr_results_whisper.csv` and `reports/mgb3_complaint_predictions_whisper.csv` contain the **full 131-clip MGB-3 test-split evaluation** (`N_EVAL = None`) for the zero-shot external Whisper Large-v3-Turbo checkpoint (`WER 44.58%`, `CER 21.10%`, `Code-Switch F1 38.46%` on `n=19` reference English words, `Semantic similarity 0.897`, `Mean RTF 0.083`).
- `outputs/predictions/asr_results_artst_v2.csv` and `reports/mgb3_complaint_predictions_artst_v2.csv` contain the **full 131-clip MGB-3 test-split evaluation** (`N_EVAL = None`) for zero-shot `MBZUAI/artst_asr_v2` (`WER 54.24%` / `51.49%` repeat-removed, `CER 29.32%`, `Code-Switch F1 16.00%` on `n=19` reference English words, `Semantic similarity 0.839`, `Mean RTF 0.117`).
- `outputs/predictions/asr_results_whisper_small_zeroshot.csv` and `outputs/predictions/asr_results_whisper_small_lora.csv` contain the **full 131-clip MGB-3 test-split evaluation** from `mgb3_whisper_small_lora.ipynb`: `openai/whisper-small` zero-shot (`WER 76.95%`, `CER 45.76%`, `Code-Switch F1 0.00%` on `n=19`, `Semantic similarity 0.804`, `Mean RTF 0.150`) vs. after MGB-3 LoRA fine-tuning on `train_manifest.csv` / `val_manifest.csv` (`WER 66.55%`, `CER 30.95%`, `Code-Switch F1 0.00%` on `n=19`, `Semantic similarity 0.836`, `Mean RTF 0.122`). Local checkpoints remain ignored under `Model_phase/checkpoints/`.
- `outputs/predictions/asr_results_artst_v2_lora.csv` contains the **full 131-clip MGB-3 test-split evaluation** from `mgb3_artst_lora.ipynb`: `MBZUAI/artst_asr_v2` with LoRA (`WER 50.20%`, `CER 24.13%`, `Code-Switch F1 9.52%` on `n=19` reference English words, `Semantic similarity 0.865`, `Mean RTF 0.126`). Against zero-shot ArTST v2, LoRA improves WER by 4.04 percentage points and CER by 5.19 points, and raises semantic similarity by 0.026; English code-switch F1 falls by 6.48 points. The test has only 19 reference English words, so code-switch scores are especially sensitive to individual words.
- ArTST v2 LoRA training uses 921 train and 102 validation clips, source-disjoint from the 131-clip test split. It targets `q_proj` and `v_proj` with rank 16, alpha 32, dropout 0.05, and trains 1,179,648 parameters (0.7742% of 152,370,048). Training is configured for up to five epochs with early stopping (patience 2); the saved notebook run shows four completed epochs. Best validation WER was 59.79% at epoch 2, which is the checkpoint-selection metric. Validation loss continued to its minimum at epoch 4 (0.4248), so the lowest-loss epoch is not the selected checkpoint. The run used an NVIDIA GeForce RTX 4050 Laptop GPU.
- `reports/mgb3_model_comparison_full_test.csv` preserves the original six-row clean full-test comparison (five ASR baselines plus the archived CTC attempt) for existing demo compatibility. Use `reports/mgb3_model_comparison_all.csv` for the consolidated original run catalog; regenerate it with the comparison builder.

### SeamlessM4T and Whisper Large-v3-Turbo fusion runs

Three additional notebooks evaluate SeamlessM4T-v2-Large, fuse its N-best hypotheses with Whisper Large-v3-Turbo, and fine-tune the Whisper checkpoint with LoRA on the 921-record MGB-3 train split. All four CSV exports cover the same 131-record test split. Whisper LoRA uses the external Egyptian code-switch checkpoint as its base; it is not trained from scratch.

| Model | WER ↓ | CER ↓ | English-word F1 ↑ (`n=19`) | Semantic similarity ↑ | Mean RTF ↓ |
|---|---:|---:|---:|---:|---:|
| SeamlessM4T-v2-Large, zero-shot | 36.19% | 19.03% | 0.00% | 0.927 | 0.113 |
| Seamless + Whisper Large-v3-Turbo, zero-shot fusion | 39.03% | 20.51% | 34.78% | 0.913 | 0.261 |
| Whisper Large-v3-Turbo + LoRA | 39.75% | 17.54% | 37.04% | 0.920 | 1.154 |
| Seamless + Whisper Large-v3-Turbo + LoRA fusion | **35.59%** | **16.04%** | 37.04% | 0.921 | 1.266 |

The LoRA run completed five epochs (290 optimizer steps). Its best checkpoint was selected by validation WER 36.95% at epoch 4 (checkpoint 232); epoch 5 ended at 38.10%. Checkpoints and the adapter remain local under the ignored `Model_phase/checkpoints/` directory. The RTF for each fusion is the sum of the two sequential model inference times; the saved CSVs were corrected to include the measured Seamless time when an older N-best cache lacked timing metadata.

One Whisper-LoRA test output (`mgb3_000835`) contains a long repeated-token loop: 360 hypothesis tokens for a 57-token reference, producing a valid per-record WER of 607%. The result is retained as observed model behavior and should be treated as a decoding failure case, not a normal transcript. The fusion output for that record is 35.09% WER. Code-switch F1 is based on only 19 English reference words and is preliminary.

Prediction files: `asr_results_seamless_m4t_v2_large.csv`, `asr_results_seamless_whisper_fusion_zeroshot.csv`, `asr_results_whisper_large_v3_turbo_lora_clean.csv`, and `asr_results_seamless_whisper_fusion_lora_clean.csv`. Their N-best caches are stored beside them as `nbest_*.json` files.

![SeamlessM4T and Whisper fusion results on the MGB-3 test split](Model_phase/reports/figures/seamless_whisper_fusion_results.svg)

Regenerate this chart from the four prediction CSVs with `python Model_phase\scripts\plot_seamless_whisper_results.py`.

### Augmentation experiment audit (new runs)

The two LoRA notebooks apply augmentation to training examples and evaluate on clean validation/test audio. The held-out test scores did not improve over the earlier clean-audio baselines: ArTST v2 + LoRA changed from WER/CER 50.20%/24.13% to 52.47%/25.14%; Whisper-small + LoRA changed from 66.55%/30.95% to 67.28%/32.21%. The best validation WERs also worsened slightly (ArTST 59.79% to 60.39%; Whisper-small 62.24% to 63.27%). Treat these as exploratory runs, not evidence that the current augmentation helps.

The two zero-shot augmentation copies were actually **inference perturbation stress tests**: they add transformations to the held-out evaluation audio before decoding, without training. Their WER rose to 77.07% for ArTST v2 and 87.06% for the external Whisper Large-v3-Turbo checkpoint. These are robustness/stress results and must not be presented as train-augmented model performance. Their notebooks and outputs now use explicit `inference_perturbed` / `perturbation_stress` names.

The archived v1 LoRA augmentation implementation had limitations: each training record got the same seeded waveform every epoch, and timing shift plus fixed-length speed perturbation could clip speech while retaining the full transcript. The two LoRA notebooks are now corrected for v2: pitch/noise-only transforms, fresh deterministic draws per training fetch, and clean validation/test audio. V2 has not been trained yet; its outputs use separate `_train_augmented_v2.csv` names. The v1 metrics remain explicitly archived and do not show an augmentation benefit. The canonical clean baseline comparison remains in `mgb3_model_comparison_full_test.csv`; the all-runs catalog marks split, training scope, augmentation scope, evaluation-audio condition, and output path explicitly.

![Clean baseline, train-time augmentation, and inference-perturbation stress results](Model_phase/reports/figures/augmentation_experiment_results.svg)

The clean Whisper-small zero-shot rerun is preserved separately because its predictions had overwritten the canonical baseline file. The original baseline CSV has been restored; the rerun is identified as such in the master catalog. Qwen3-ASR remains a 102-clip validation pilot, not a test-set rank.

### Model ranking on this test split

The five original baseline prediction files use the same 131 test records and the same `normalized_no_ellipses` references. Within that original baseline set, **Whisper Large-v3-Turbo is the strongest overall result**: it has the lowest WER/CER (44.58% / 21.10%), the highest code-switch F1 (38.46%), the highest semantic similarity (0.897), and the fastest mean RTF (0.083). This is a zero-shot evaluation of an external code-switch checkpoint, not a model fine-tuned by this project.

Among the original baseline models fine-tuned on MGB-3, **ArTST v2 + LoRA has the lowest WER and CER** (50.20% / 24.13%). LoRA improved ArTST's WER and CER versus its zero-shot baseline, but its English-word F1 decreased from 16.00% to 9.52%. Whisper-small LoRA also improved over its zero-shot baseline, though its WER remains higher (66.55%). The English-word F1 values are based on only 19 English reference words and should be treated as preliminary.

| Model | WER ↓ | CER ↓ | English-word F1 ↑ | Semantic similarity ↑ | Mean RTF ↓ |
|---|---:|---:|---:|---:|---:|
| Whisper Large-v3-Turbo (external, zero-shot) | 44.58% | 21.10% | 38.46% | 0.897 | 0.083 |
| ArTST v2 + LoRA | 50.20% | 24.13% | 9.52% | 0.865 | 0.126 |
| ArTST v2 (zero-shot) | 54.24% | 29.32% | 16.00% | 0.839 | 0.117 |
| Whisper-small + LoRA | 66.55% | 30.95% | 0.00% | 0.836 | 0.122 |
| Whisper-small (zero-shot) | 76.95% | 45.76% | 0.00% | 0.804 | 0.150 |

The comparison CSV includes precision, recall, support count, and run scope. Error rates and semantic scores reflect the saved prediction files; code-switch metrics use exact English-token matches.

### Plots from the current results

The following charts show the full 131-clip test results and the recorded ArTST LoRA validation trajectory:

![Full test-set WER and CER comparison across five models](Model_phase/reports/figures/full_test_error_rates.svg)

![Full test-set mean real-time factor across five models](Model_phase/reports/figures/full_test_mean_rtf.svg)

![English-word code-switch F1 comparison across five models (19 reference words)](Model_phase/reports/figures/full_test_code_switch_f1.svg)

![ArTST v2 LoRA training and validation metrics by epoch](Model_phase/reports/figures/artst_lora_training_history.svg)

The earlier three-clip smoke-run charts below are kept only as setup diagnostics; do not use them to rank models.

![WER and CER comparison for the three-clip MGB-3 smoke run](Model_phase/reports/figures/asr_error_rates_smoke_run.svg)

![Per-record real-time factor comparison for the three-clip MGB-3 smoke run](Model_phase/reports/figures/asr_rtf_per_record_smoke_run.svg)

Files named `demo_complaint_report_simulated_dates_<run>.csv` contain illustrative rows with simulated dates. They are not model predictions or MGB-3 results.

Each notebook's final save cell writes:

- `outputs/predictions/asr_results_<model>.csv`: model hypotheses and evaluation fields.
- `reports/mgb3_complaint_predictions_<model>.csv`: complaint labels from that model's MGB-3 hypotheses, with no fabricated dates.
- `reports/demo_complaint_report_simulated_dates_<run>.csv`: illustrative demo reports with simulated dates, not real ASR results.

### Running

Open a notebook from this repository, select the `egyptian_asr_data` Jupyter kernel, and run cells in order. The notebook reads manifests and audio from `Data_phase`; audio remains local, while the current split manifests are tracked in Git. Start with `N_EVAL = 3` to confirm the path and model, then decide whether to run the full test split.

### Set up the model libraries

Activate the same environment created from `Data_phase/environment.yml`, then install the additional model packages:

```powershell
conda activate egyptian_asr_data
python -m pip install transformers accelerate peft sentence-transformers sentencepiece protobuf
```

Install PyTorch separately for your machine. For NVIDIA GPU support, select **Windows / Pip / Python / CUDA** on the [official PyTorch installation page](https://pytorch.org/get-started/locally/) and run its generated command in the activated environment. Verify GPU access with:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"
```

In VS Code, select the `egyptian_asr_data` interpreter/kernel. The notebooks locate `Data_phase` relative to the repository, so teammates can clone the private repository into a different drive or folder.
