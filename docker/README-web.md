# Group 05 Web Submission Images (`fusion` + `whisper` backup)

Both images start Streamlit on `0.0.0.0:8501` with **no CLI arguments**, read sample clips optionally from `/data` (read-only), write logs/transcripts only to `/out`, run as non-root user `runner`, and keep all weights offline under `/app/models`.

## 1. Stage the Whisper LoRA adapter (once)

```powershell
python docker\stage_web_assets.py
```

## 2. Build both candidates (`linux/amd64`, no extra attestations)

### Option A — Compact Backup Image (`Whisper-Turbo + MGB-3 LoRA INT8` only, `< 5 GB`)
```powershell
docker build --platform linux/amd64 --provenance=false --sbom=false --build-arg ASR_BACKEND=whisper -f Dockerfile.web -t ghcr.io/mariam1611/proj-g05:whisper-backup .
```

### Option B — Full Fusion Image (`Seamless INT8 + Whisper-Turbo LoRA INT8`)
```powershell
docker build --platform linux/amd64 --provenance=false --sbom=false --build-arg ASR_BACKEND=fusion -f Dockerfile.web -t ghcr.io/mariam1611/proj-g05:fusion .
```

Check exact image sizes before selecting which tag becomes `:submission`:

```powershell
docker images --format "{{.Repository}}:{{.Tag}}`t{{.Size}}" ghcr.io/mariam1611/proj-g05
```

## 3. Test under exact grader limits (4 CPUs, 8 GB RAM, read-only rootfs, non-root)

Replace `<TAG>` with `whisper-backup` or `fusion` (or `submission` once tagged):

```powershell
$audioPath = (Resolve-Path 'Data_phase\data\interim\MGB-3\audio').Path
$outPath = (Resolve-Path 'sample_out').Path

docker run --rm -d --name webtest --platform linux/amd64 `
  -p 127.0.0.1:8501:8501 `
  --read-only --tmpfs /tmp:rw,size=2g,exec,mode=1777 `
  --cap-drop ALL --security-opt no-new-privileges `
  --memory 8g --cpus 4 `
  -v "${audioPath}:/data:ro" -v "${outPath}:/out:rw" `
  ghcr.io/mariam1611/proj-g05:<TAG>

Start-Sleep -Seconds 20
curl.exe -fsS -o NUL -w "health: %{http_code}`n" http://127.0.0.1:8501/
docker logs --tail 50 webtest
```

Open `http://127.0.0.1:8501`, test **Analyze call**, check latency and `sample_out/`, then clean up:

```powershell
docker rm -f webtest
```

## 4. Tag winner as `:submission`, push to GHCR, and re-verify by digest

```powershell
docker tag ghcr.io/mariam1611/proj-g05:<WINNER_TAG> ghcr.io/mariam1611/proj-g05:submission
Get-Content "$HOME\ghcr_token.txt" | docker login ghcr.io -u mariam1611 --password-stdin
docker push ghcr.io/mariam1611/proj-g05:submission
```
