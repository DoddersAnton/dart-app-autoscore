#!/usr/bin/env bash
# Quick update after install.sh: copies the code into place, reinstalls the
# package and restarts the scorer. Run on the Pi:  sudo ./deploy/update.sh [--kiosk]
# --kiosk also restarts the screen (needed to pick up page changes).
set -euo pipefail
APP=/opt/dart-app-autoscore
SRC="$(cd "$(dirname "$0")/.." && pwd)"

rsync -a --delete --exclude .venv --exclude .git --exclude config/settings.toml \
  --exclude config/calibration.json --exclude config/device-token "$SRC/" "$APP/"
# Same version number every time, so force the reinstall; deps are already there.
"$APP/.venv/bin/pip" install --quiet --no-deps --force-reinstall "$APP"
chown -R autoscore:autoscore "$APP"
systemctl restart autoscore.service
if [ "${1:-}" = "--kiosk" ]; then systemctl restart getty@tty1.service; fi
echo "Updated. Scorer: $(systemctl is-active autoscore.service)"
