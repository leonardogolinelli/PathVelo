# Multi-target Dockerfile for LineageVI (CPU and CUDA)
# Build CUDA image (default):
#   docker build --target cuda -t lineagevi:cuda .
# Build lightweight CPU image:
#   docker build --target cpu -t lineagevi:cpu .

FROM python:3.11-slim AS cpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch>=2.1 && \
    pip install .

CMD ["python", "-c", "import lineagevi as lvi, torch; print('LineageVI', lvi.__version__, '| PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())"]


FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime AS cuda
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --upgrade pip && \
    pip install --no-deps . && \
    pip install "anndata>=0.10" "numpy>=1.24" "scipy>=1.11" "pandas>=2.0" \
                "matplotlib>=3.7" "scanpy>=1.10" "scikit-learn>=1.3"

CMD ["python", "-c", "import lineagevi as lvi, torch; print('LineageVI', lvi.__version__, '| PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())"]
