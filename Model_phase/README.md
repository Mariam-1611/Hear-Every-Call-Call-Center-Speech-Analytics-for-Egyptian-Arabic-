# Model Phase

This phase evaluates the ArTST v2 and Whisper ASR notebooks on the local MGB-3 test split and demonstrates a downstream complaint-analysis workflow.

## Layout

- `notebooks/`: model evaluation notebooks.
- `outputs/predictions/`: ASR prediction tables, one file per model.
- `reports/`: downstream complaint reports.

## Current result scope

The checked-in ASR CSVs are smoke runs on **3 test clips** (`N_EVAL = 3`). They confirm that the notebooks ran, but they are not full-split benchmark scores. Set `N_EVAL = None` only when ready to evaluate the complete test split.

`demo_complaint_report_simulated_dates.csv` contains 300 rows built from 12 hand-written demo utterances repeated 25 times. Its dates are simulated, and it is not a model prediction or an MGB-3 result.

Each notebook's final save cell writes:

- `outputs/predictions/asr_results_<model>.csv`: model hypotheses and evaluation fields.
- `reports/mgb3_complaint_predictions_<model>.csv`: complaint labels from that model's MGB-3 hypotheses, with no fabricated dates.
- `reports/demo_complaint_report_simulated_dates.csv`: the illustrative demo report.

## Running

Open a notebook from this repository, select the `egyptian_asr_data` Jupyter kernel, and run cells in order. The notebook reads manifests and audio from `Data_phase`; that local data is not included in Git. Start with `N_EVAL = 3` to confirm the path and model, then decide whether to run the full test split.
