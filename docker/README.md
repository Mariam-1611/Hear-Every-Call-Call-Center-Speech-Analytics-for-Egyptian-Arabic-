# Docker status

The current image is a **saved-results demo**. Its default command displays the
committed 131-clip comparison, prediction examples, per-clip error counts, and
SVG charts. It does not load a base ASR model or rerun evaluation. The image
contains the root `README.md` and a staged progress report at
`/app/PROJECT_STATUS.md` covering data preparation, modeling, error analysis,
known limitations, and next steps. The local code-switch data audit is bundled
at `/app/source/Data_phase/docs/codeswitch_dataset_audit.md`.

The LoRA adapters and base checkpoints are local-only and are not included in
the image or Git. The saved-results demo does not need them. Reproducing ASR
inference requires downloading the checkpoints `MBZUAI/artst_asr_v2`,
`openai/whisper-small`, and the external Whisper Large-v3-Turbo checkpoint.
MGB-3 audio is also kept outside the image until its redistribution terms are
confirmed. The current Hugging Face dataset page does
not display a license; the ArTST v2 model card lists CC BY-NC 4.0.

Build and run this interim demo from the repository root:

```powershell
docker build -t hear-every-call:mgb3-candidate .
docker run --rm hear-every-call:mgb3-candidate
```

Before this can be treated as the final submission image, the project still
needs an inference runner that loads the models and evaluates the test set,
plus a CPU execution path demonstrated to finish within five minutes. The
current notebook timing already exceeds that limit on a GPU, so the complete
131-clip CPU evaluation needs a faster evaluation strategy or mentor approval
for an alternate scope. A three-clip, int8 ArTST CPU pilot ran at RTF 0.208,
which projects to about 11 minutes for the full test audio even with one beam.
