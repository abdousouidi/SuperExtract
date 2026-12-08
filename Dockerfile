# Pinned Linux reproducibility container for SuperExtract (IJDAR 2026 release)
# Supports cgroup v2 memory verification on Linux hosts/VMs.
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OMP_THREAD_LIMIT=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        poppler-utils \
        time \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml README.md LICENSE requirements-linux-lock.txt ./
COPY superextract ./superextract
COPY examples ./examples
COPY tests ./tests
COPY benchmarks ./benchmarks
COPY experiments ./experiments
COPY results ./results
COPY paper ./paper
COPY reproduce_paper.py rebuild_pub_eval_gold.py ./

RUN pip install --no-cache-dir -r requirements-linux-lock.txt \
    && pip install --no-cache-dir --no-deps -e .

CMD ["python", "reproduce_paper.py", "--help"]
