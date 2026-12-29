#!/usr/bin/env bash
# From a laptop: copy this repo to the Pi and run update.sh there.
#   ./deploy/push.sh [--kiosk]        (host: $AUTOSCORE_HOST, default "autoscore")
# Needs SSH access to the Pi, e.g. a "Host autoscore" entry in ~/.ssh/config.
set -euo pipefail
HOST="${AUTOSCORE_HOST:-autoscore}"
cd "$(dirname "$0")/.."
rsync -az --delete --exclude .venv --exclude .git --exclude __pycache__ --exclude .pytest_cache \
  --exclude '*.egg-info' --exclude config/settings.toml --exclude config/calibration.json \
  --exclude config/device-token ./ "$HOST:dart-app-autoscore/"
ssh "$HOST" "sudo ./dart-app-autoscore/deploy/update.sh $*"
