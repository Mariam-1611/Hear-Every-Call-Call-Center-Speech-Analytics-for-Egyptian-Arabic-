# MGB-3 ASR error analysis

All five model outputs are compared against the same normalized test references. The CSV contains every model/clip pair and its word-level edit counts.

| Model | Clips | WER | Substitutions | Deletions | Insertions |
|---|---:|---:|---:|---:|---:|
| Whisper Large-v3-Turbo (external CS) | 131 | 44.58% | 2088 | 851 | 558 |
| ArTST v2 + LoRA | 131 | 50.20% | 2711 | 793 | 434 |
| ArTST v2 zero-shot | 131 | 54.24% | 2547 | 1164 | 544 |
| Whisper-small + LoRA | 131 | 66.55% | 3246 | 545 | 1430 |
| Whisper-small zero-shot | 131 | 76.95% | 3463 | 1201 | 1373 |

## Hard cases appearing across models

These are clips with high per-utterance WER in multiple systems. Use them as representative examples in the report; the full set is retained in the CSV.

| Record | Source group | Models with row WER ≥ 100% |
|---|---|---:|
| mgb3_000425 | moviesDrama_71 | 5 |
| mgb3_000825 | sports_47 | 4 |
| mgb3_000870 | cooking_23 | 4 |
| mgb3_000875 | cooking_23 | 4 |
| mgb3_000590 | cooking_27 | 3 |
| mgb3_000593 | cooking_27 | 2 |
| mgb3_000595 | cooking_27 | 2 |
| mgb3_000605 | cooking_27 | 2 |
| mgb3_000820 | sports_47 | 2 |
| mgb3_000823 | sports_47 | 2 |

Code-switch F1 should be interpreted with its support size: the MGB-3 test references contain only 19 English words.

Regenerate with `python Model_phase/scripts/analyze_errors.py` in the project environment.
