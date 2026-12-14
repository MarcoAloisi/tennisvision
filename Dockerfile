# syntax=docker/dockerfile:1
# Build context is the repo root: docker build -t tennisvision .
# Base images are pinned by digest (immutable); Dependabot updates tag and digest together.
# Python 3.13 matches .python-version.

FROM ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 AS uv

# ---- builder: install the locked dependencies and the package into /opt/venv ----
FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS builder
COPY --from=uv /uv /uvx /bin/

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
FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS runtime

LABEL org.opencontainers.image.source="https://github.com/MarcoAloisi/tennisvision" \
      org.opencontainers.image.description="Tennis match analysis from broadcast video" \
      org.opencontainers.image.licenses="AGPL-3.0-only"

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

# The slim image has no curl: ask the app with Python's standard library.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]

CMD ["uvicorn", "tennisvision.web:app", "--host", "0.0.0.0", "--port", "8000"]
