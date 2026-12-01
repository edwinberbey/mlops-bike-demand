#!/usr/bin/env bash
# Copia a WSL lo que Claude escribe en E:\2026\11.MLOps\mlops-bike-demand.
# --update: NO pisa archivos que sean más nuevos en WSL (tus cambios se respetan).
# Uso (desde Ubuntu):  bash /mnt/e/2026/11.MLOps/mlops-bike-demand/scripts/sync_to_wsl.sh
set -euo pipefail
SRC="/mnt/e/2026/11.MLOps/mlops-bike-demand/"
DST="${1:-$HOME/projects/mlops-bike-demand}/"
mkdir -p "$DST"
rsync -rlt --update --itemize-changes --no-perms --chmod=D755,F644 \
  --exclude '.git/' --exclude '.env' \
  --exclude 'data/raw/*' --exclude 'data/processed/*' --exclude 'reports/*' \
  --exclude 'scripts/.keep' \
  "$SRC" "$DST"
echo "Sincronizado en $DST"
