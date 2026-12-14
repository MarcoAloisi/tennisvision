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
  ghcr.io/astral-sh/uv:0.13.15-python3.13-trixie-slim sh -c '
    set -eu
    mkdir /work
    tar -C /src --exclude=./.venv --exclude=./.git --exclude=./.claude --exclude=./data --exclude=./models --exclude=./.mutation --exclude=./.env --exclude=./*.env -cf - . | tar -C /work -xf -
    cd /work
    uv sync --locked -q --group mutation
    # Keep going to write the results, but report mutmut's exit status instead of hiding it.
    status=0
    uv run -q --no-sync mutmut run --max-children "${MUTMUT_CHILDREN:-$(nproc)}" "$@" > /out/run.log 2>&1 || status=$?
    uv run -q --no-sync mutmut results --all true > /out/results.txt
    echo "mutmut run exit status: $status (log in .mutation/run.log)"
    tail -3 /out/run.log
  ' sh "$@"
