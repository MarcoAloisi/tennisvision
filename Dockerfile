# syntax=docker/dockerfile:1
# Build context is the repo root: docker build -t tennisvision .
ARG PYTHON_VERSION=3.13

# ---- builder: resolve and install the locked dependencies into /opt/venv ----
FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.10.9 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /build

# Dependencies only: this layer is rebuilt when pyproject.toml or uv.lock change,
# not when the code changes.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev

# ---- runtime: slim image with the venv and the code, no uv, no build tools ----
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1

RUN groupadd --system --gid 1000 app \
 && useradd --uid 1000 --gid app --create-home app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY app/ /app/

# main.py mounts static/ and output_files/ at import time and crashes without them.
# compose.yaml replaces these with bind mounts; the app user must be able to write to them.
RUN install -d -o app -g app static output_files input_files models

USER app
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
