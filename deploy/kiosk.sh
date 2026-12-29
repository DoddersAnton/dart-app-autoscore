#!/usr/bin/env bash
# Full-screen scoring UI on the 7" display. Started by the kiosk user's
# auto-login session (see install.sh). Waits for the scorer, then opens Chromium.
set -euo pipefail
URL="http://127.0.0.1:8080"
until curl -sf "$URL/api/health" >/dev/null; do sleep 1; done
BROWSER=$(command -v chromium || command -v chromium-browser)
exec "$BROWSER" --kiosk --noerrdialogs --disable-infobars --incognito \
  --check-for-update-interval=31536000 --disable-features=Translate \
  --disk-cache-size=1 --renderer-process-limit=1 "$URL/"
