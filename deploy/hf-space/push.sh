#!/usr/bin/env bash
# Publishes the current working tree's serving code to the Hugging Face Space, which then rebuilds from the Dockerfile.
# Usage: deploy/hf-space/push.sh [space-id]    (needs `hf auth login` first)
set -euo pipefail

SPACE_ID="${1:-nhablani99/hand-gesture-classifier}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HF="${HF:-$REPO_ROOT/venv/bin/hf}"
command -v "$HF" >/dev/null || HF=hf

# Stage exactly what the Docker build needs, so nothing else in the repo (data/, notebooks, .env) can be published.
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cd "$REPO_ROOT"
mkdir -p "$STAGE/tests"
cp Dockerfile .dockerignore requirements.txt requirements-serve.txt LICENSE ./*.py "$STAGE/"
cp -R static "$STAGE/static"
cp tests/model_files.sha256 "$STAGE/tests/"
# The Space needs its own README: Spaces read their config (sdk, port, license) from its YAML front matter.
cp deploy/hf-space/README.md "$STAGE/README.md"

COMMIT="$(git rev-parse --short HEAD)"
DIRTY="$(git status --porcelain --untracked-files=no | grep -q . && echo " (with uncommitted changes)" || true)"

# --delete removes Space files that no longer exist locally; the staged upload then puts back everything current.
"$HF" upload "$SPACE_ID" "$STAGE" . --repo-type space --delete "*" \
  --commit-message "Deploy ${COMMIT}${DIRTY}"

echo "Pushed. Follow the build with: $HF spaces logs $SPACE_ID --build"
echo "Live at: https://${SPACE_ID/\//-}.hf.space"
