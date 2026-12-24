#!/usr/bin/env bash
set -euo pipefail

PHASE_BRANCH="${1:?Usage: ./scripts/promote_phase.sh phase-<1..6>}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

git rev-parse --verify "$PHASE_BRANCH" >/dev/null

echo "[1/3] Merging $PHASE_BRANCH -> integration..."
git checkout integration
git merge --no-ff "$PHASE_BRANCH" -m "merge: integrate $PHASE_BRANCH"

echo "[2/3] Merging integration -> testing and running pytest..."
git checkout testing
git merge --no-ff integration -m "test: verify $PHASE_BRANCH"
./venv/bin/python -m pytest -q

echo "[3/3] Promoting testing -> final..."
git checkout final
git merge --no-ff testing -m "release: promote $PHASE_BRANCH to final"

echo "Promoted $PHASE_BRANCH -> integration -> testing -> final."
