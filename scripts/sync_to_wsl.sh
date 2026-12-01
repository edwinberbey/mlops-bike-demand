#!/usr/bin/env bash
# Copia a WSL lo que Claude escribe en E:\2026\11.MLOps\mlops-bike-demand.
#
#   bash /mnt/e/2026/11.MLOps/mlops-bike-demand/scripts/sync_to_wsl.sh          # SOLO muestra qué cambiaría
#   bash /mnt/e/2026/11.MLOps/mlops-bike-demand/scripts/sync_to_wsl.sh --apply  # copia de verdad
#
# --update: no pisa archivos más nuevos en WSL. Después de --apply revisa con `git status` / `git diff`.
# No borra nada en WSL: si Claude renombra un archivo, te avisará para que hagas `git rm` del viejo.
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
  echo ">> DRY-RUN: no se copió nada. Si la lista se ve bien, repite con --apply"
else
  echo ">> Sincronizado en $DST — revisa con: cd $DST && git status && git diff"
fi
