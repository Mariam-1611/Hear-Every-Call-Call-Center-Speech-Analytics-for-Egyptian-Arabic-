FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf_cache \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*

COPY docker/requirements.txt /app/docker/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 && \
    pip install --no-cache-dir -r /app/docker/requirements.txt

COPY docker/prefetch_models.py /app/docker/prefetch_models.py
RUN python /app/docker/prefetch_models.py

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY README.md PROJECT_STATUS.md /app/
COPY Data_phase/configs/ /app/Data_phase/configs/
COPY Data_phase/docs/ /app/Data_phase/docs/
COPY Data_phase/scripts/ /app/Data_phase/scripts/
COPY Data_phase/src/ /app/Data_phase/src/
COPY Data_phase/data/manifests/ /app/Data_phase/data/manifests/
COPY docker/staged/test_audio/ /app/Data_phase/data/interim/MGB-3/audio/

COPY Model_phase/notebooks/ /app/Model_phase/notebooks/
COPY Model_phase/scripts/ /app/Model_phase/scripts/
COPY Model_phase/src/ /app/Model_phase/src/
COPY Model_phase/outputs/ /app/Model_phase/outputs/
COPY Model_phase/reports/ /app/Model_phase/reports/
COPY docker/staged/checkpoints/ /app/Model_phase/checkpoints/

COPY docker/demo.py docker/README.md docker/stage_docker_assets.py /app/docker/

CMD ["python", "/app/docker/demo.py"]
