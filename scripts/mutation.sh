#!/usr/bin/env sh
# Mutation testing with mutmut. mutmut forks, so it needs Linux: this runs it in a
# throwaway container on a copy of the repo. Results land in .mutation/.
#   scripts/mutation.sh                         # every module
#   scripts/mutation.sh "tennisvision.render*"  # one module
set -eu
mkdir -p .mutation
docker run --rm \
  -v "$(pwd)":/src:ro \
  -v "$(pwd)/.mutation":/out \
  -v tennisvision-uv-cache:/root/.cache/uv \
  -e MUTMUT_CHILDREN \
  python:3.13-slim sh -c '
    set -eu
    pip install -q uv==0.10.9
    mkdir /work
    tar -C /src --exclude=./.venv --exclude=./.git --exclude=./.claude --exclude=./data --exclude=./models --exclude=./.mutation --exclude=./.env --exclude=./*.env -cf - . | tar -C /work -xf -
    cd /work
    uv sync --locked -q
    uv run -q --with mutmut==3.* --with pytest-timeout mutmut run --max-children "${MUTMUT_CHILDREN:-$(nproc)}" "$@" > /out/run.log 2>&1 || true
    uv run -q --with mutmut==3.* --with pytest-timeout mutmut results --all true > /out/results.txt
    tail -3 /out/run.log
  ' sh "$@"
