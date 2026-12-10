FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

COPY README.md /app/README.md
COPY PROJECT_STATUS.md /app/PROJECT_STATUS.md
COPY Data_phase/scripts/ /app/source/Data_phase/scripts/
COPY Data_phase/src/ /app/source/Data_phase/src/
COPY Data_phase/configs/ /app/source/Data_phase/configs/
COPY Data_phase/docs/ /app/source/Data_phase/docs/
COPY Model_phase/notebooks/ /app/source/Model_phase/notebooks/
COPY Model_phase/scripts/ /app/source/Model_phase/scripts/
COPY docker/demo.py /app/demo.py
COPY Model_phase/reports/mgb3_model_comparison_full_test.csv /app/results/model_comparison.csv
COPY Model_phase/reports/error_analysis.md /app/results/error_analysis.md
COPY Model_phase/reports/error_analysis_all_test.csv /app/results/error_analysis_all_test.csv
COPY Model_phase/outputs/predictions/ /app/results/predictions/
COPY Model_phase/reports/figures/ /app/results/figures/

CMD ["python", "/app/demo.py"]
