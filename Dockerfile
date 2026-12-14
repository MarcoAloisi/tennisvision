# syntax=docker/dockerfile:1
# Build context is the repo root: docker build -t tennisvision .
ARG PYTHON_VERSION=3.13

# ---- builder: install the locked dependencies and the package into /opt/venv ----
FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /bin/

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
    uv sync --locked --no-dev --no-install-project

# The package itself, installed non-editable so the runtime image needs no source tree.
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/ src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# ---- runtime: slim image with the venv only, no uv, no build tools ----
FROM python:${PYTHON_VERSION}-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    TENNISVISION_DATA_DIR=/app/data \
    TENNISVISION_MODELS_DIR=/app/models

RUN groupadd --system --gid 1000 app \
 && useradd --uid 1000 --gid app --create-home app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
# compose.yaml mounts the weights read-only on models/ and job files on data/.
RUN install -d -o app -g app data models

USER app
EXPOSE 8000

CMD ["uvicorn", "tennisvision.web:app", "--host", "0.0.0.0", "--port", "8000"]
