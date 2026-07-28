#!/usr/bin/env bash
# Build the Canvas submission archive WITHOUT the large public assets
# (handout: "Do not upload large public datasets" — README points to
# download_assets.py instead).  Run from anywhere:
#   bash <repo>/make_archive.sh
set -euo pipefail
# Derive the repo directory name dynamically from this script's own location,
# so it works whatever the clone is named (e.g. lora-vs-full-qwen2.5). The
# README lives INSIDE the repo, so it is included via "$REPO" and not tarred
# separately from the parent.
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(basename "$REPO_DIR")"
cd "$REPO_DIR/.."
OUT="${REPO}-submission.tar.gz"
tar --exclude="${REPO}/assets" \
    --exclude="${REPO}/data" \
    --exclude="${REPO}/results/runs" \
    --exclude="${REPO}/results/logs" \
    --exclude="${REPO}/**/__pycache__" \
    --exclude='*.aux' --exclude='*.log' --exclude='*.out' \
    --exclude='*.toc' --exclude='*.nav' --exclude='*.snm' \
    -czf "$OUT" "$REPO"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1)) — verify with: tar -tzf $OUT | head"
