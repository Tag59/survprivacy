#!/usr/bin/env bash
# Definition of done: run at the end of every task (see CLAUDE.md).
set -uo pipefail
cd "$(dirname "$0")/.."

if [ -z "${PYTHON:-}" ]; then
    PYTHON=python
    [ -x .venv/bin/python ] && PYTHON=.venv/bin/python
fi

status=0
step() {
    echo "== $1"
    shift
    "$@" || { echo "FAIL (exit $?)"; status=1; }
}

step "lint" "$PYTHON" -m ruff check .
step "format" "$PYTHON" -m ruff format --check .
step "tests, CPU only, 2 minutes at most" \
    env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= timeout 120 "$PYTHON" -m pytest
step "patient data and published numbers" "$PYTHON" scripts/repo_checks.py

[ "$status" -eq 0 ] && echo "VERIFIED" || echo "NOT VERIFIED"
exit "$status"
