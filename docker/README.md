# Docker Submission & Offline CPU Verification

The latest user-provided terminal log shows a successful rebuild for `mariam1611/dsai456-2627-hear-every-call:final`. Staging copied 131 test WAVs and two LoRA adapters (113.82 MB); the cached build completed in 10.2 seconds, and the default CPU run evaluated five clips in 55.9 seconds. The README/status text has since been updated with this run, so rebuild once more before pushing if the image must contain the latest docs. The image packages the **Hear Every Call — Egyptian Arabic Speech Analytics** project:

- **Base image:** `python:3.11.11-slim-bookworm` with `libsndfile1`
- **Pinned runtime dependencies:** `torch==2.15.0` (CPU wheel) + `docker/requirements.txt`
- **Fixed seed:** `SEED = 42` (`random`, `numpy`, `torch`, `PYTHONHASHSEED=42`)
- **Bundled weights (no training at demo time):**
  - Cached `MBZUAI/artst_asr_v2` + trained `artst_v2_mgb3_lora/best_lora_adapter`
  - Cached `openai/whisper-small` + trained `whisper_small_mgb3_lora/best_lora_adapter`
- **Bundled test data & analytics:**
  - All 131 MGB-3 test WAVs + `test_manifest.csv`
  - Acoustic vocal tone & shouting detector + call-center complaint analytics (`Model_phase/src/call_analytics.py`)
  - Full 131-clip benchmark CSV, training curves (epoch tables + `.svg` figures), and 655-pair error analysis (`Model_phase/reports/`)

## Rebuild and Run (`mariam1611/dsai456-2627-hear-every-call:final`)

Run all commands from the repository root:

```powershell
# 1. Stage the 131 test WAVs and trained LoRA adapters (run once before docker build)
python docker\stage_docker_assets.py

# 2. Build the final CPU image
docker build -t mariam1611/dsai456-2627-hear-every-call:final .

# 3. Verify locally on CPU (finishes in under 5 minutes, offline)
docker run --rm mariam1611/dsai456-2627-hear-every-call:final

```

### Runtime options
- The default command live-evaluates **5 deterministic MGB-3 test clips** (`SEED = 42`, including English code-switch clips) on CPU. The latest supplied run completed in **55.9 seconds** on the current laptop. It then prints the saved 131-clip benchmark, LoRA training curves, acoustic vocal-tone and complaint analytics, and error analysis. The 131-clip scores are saved results, not a fresh full-test run by the default command.
- Optional full 131-clip CPU evaluation (takes longer than 5 minutes):
  `docker run --rm mariam1611/dsai456-2627-hear-every-call:final python /app/docker/demo.py --full`

The pasted log confirms a local build/run only; it does not confirm a Docker Hub push or a clean-machine pull. This source tree has changed since that build, so rebuild and rerun before submission. Verify the exact team repository name, private visibility, and collaborator access before publishing. The full 131-clip live evaluation is documented as exceeding five minutes; only the five-clip default live evaluation has a recorded sub-five-minute run.

## Requirement check

| Requirement | Current evidence | Status |
|---|---|---|
| Image contains project code, README, saved weights, and test audio | Dockerfile copies source/docs; image build prefetches two base models and stages their LoRA adapters plus 131 WAVs | Present in the local build design |
| No training at demo time; run on CPU | Default demo loads the saved adapters and CPU PyTorch; latest user log completed in 55.9 seconds | Demonstrated for the five-clip default |
| Evaluate the test set and show scores, curves, and error analysis | Live evaluation covers five selected clips; full 131-clip scores, curves, and error analysis are printed from saved reports | Partial: full test is not rerun live by default |
| Evaluation under five minutes | Five-clip run is under five minutes; `--full` is documented as longer than five minutes | Full-test requirement not met/verified |
| Pinned versions and fixed seed | CPU Torch and package versions are pinned; seed is 42 | Configured; clean-machine repeatability not yet checked |
| Docker Hub private repo, collaborators, clean pull/run | No registry push or clean-machine run appears in the supplied log | Pending |

## Push after clean-machine verification

```powershell
docker login
docker tag mariam1611/dsai456-2627-hear-every-call:final mariam1611/<required-team-repository>:final
docker push mariam1611/<required-team-repository>:final
```
