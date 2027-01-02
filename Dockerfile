FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

FROM base AS inference-deps
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir --index-url "$TORCH_INDEX" 'torch==2.8.0' \
 && python -m pip install --no-cache-dir 'transformers>=4.53,<5' 'sentencepiece>=0.2,<1' 'protobuf>=4,<8'

COPY pyproject.toml README.md ./
COPY src/ src/
RUN python -m pip install --no-cache-dir '.[test]'

FROM pgvector/pgvector:0.8.2-pg17-trixie
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates libbz2-1.0 libexpat1 libffi8 libgomp1 libsqlite3-0 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=inference-deps /usr/local/ /usr/local/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY alembic.ini ./
COPY migrations/ migrations/
COPY tests/ tests/
COPY container-start.sh /usr/local/bin/book-catalog-start
ENTRYPOINT ["bash", "/usr/local/bin/book-catalog-start"]
