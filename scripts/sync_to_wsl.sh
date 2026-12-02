#!/usr/bin/env bash
# Copies to WSL what Claude writes in E:\2026\11.MLOps\mlops-bike-demand.
#
#   bash /mnt/e/2026/11.MLOps/mlops-bike-demand/scripts/sync_to_wsl.sh          # ONLY shows what would change
#   bash /mnt/e/2026/11.MLOps/mlops-bike-demand/scripts/sync_to_wsl.sh --apply  # actually copies
#
# --update: doesn't overwrite newer files in WSL. After --apply, review with `git status` / `git diff`.
# Deletes nothing in WSL: if Claude renames a file, it will tell you to `git rm` the old one.
set -euo pipefail
SRC="/mnt/e/2026/11.MLOps/mlops-bike-demand/"
DST="$HOME/projects/mlops-bike-demand/"
MODE="--dry-run"
[[ "${1:-}" == "--apply" ]] && MODE=""
mkdir -p "$DST"
rsync -rlt --update --itemize-changes --no-perms --chmod=D755,F644 $MODE \
  --exclude '.git/' --exclude '.env' \
  --exclude 'data/raw/*' --exclude 'data/processed/*' --exclude 'reports/*' \
  --exclude 'scripts/.keep' \
  "$SRC" "$DST"
if [[ -n "$MODE" ]]; then
  echo ">> DRY-RUN: nothing was copied. If the list looks right, run again with --apply"
else
  echo ">> Synced to $DST — review with: cd $DST && git status && git diff"
fi
