#!/usr/bin/env bash
# Installs the autoscore on Raspberry Pi OS Lite (64-bit, Bookworm or Trixie).
# Run on the Pi:  sudo ./deploy/install.sh
# Result: on boot the Pi starts the scorer and shows the scoring screen.
set -euo pipefail
APP=/opt/dart-app-autoscore
SRC="$(cd "$(dirname "$0")/.." && pwd)"

apt-get update
# Trixie ships Chromium as "chromium"; Bookworm as "chromium-browser".
CHROMIUM=chromium
apt-cache show chromium >/dev/null 2>&1 || CHROMIUM=chromium-browser
apt-get install -y --no-install-recommends \
  python3-venv python3-opencv python3-numpy v4l-utils curl rsync \
  xserver-xorg xinit x11-xserver-utils openbox "$CHROMIUM" unclutter

id autoscore >/dev/null 2>&1 || useradd --system --groups video --home "$APP" autoscore
id kiosk >/dev/null 2>&1 || useradd --create-home --groups video kiosk

mkdir -p "$APP"
rsync -a --delete --exclude .venv --exclude .git --exclude config/settings.toml \
  --exclude config/calibration.json --exclude config/device-token "$SRC/" "$APP/"
# System OpenCV/numpy are prebuilt for the Pi; the venv reuses them.
python3 -m venv --system-site-packages "$APP/.venv"
"$APP/.venv/bin/pip" install --quiet "$APP"
[ -f "$APP/config/settings.toml" ] || cp "$APP/config/settings.example.toml" "$APP/config/settings.toml"
chown -R autoscore:autoscore "$APP"

install -m 644 "$APP/deploy/autoscore.service" /etc/systemd/system/autoscore.service
systemctl daemon-reload
systemctl enable --now autoscore.service

# Kiosk: auto-login on tty1, start X with openbox, run the kiosk script.
mkdir -p /etc/systemd/system/getty@tty1.service.d
cat > /etc/systemd/system/getty@tty1.service.d/autologin.conf <<CONF
[Service]
ExecStart=
ExecStart=-/sbin/agetty --autologin kiosk --noclear %I \$TERM
CONF
sudo -u kiosk mkdir -p /home/kiosk/.config/openbox
cat > /home/kiosk/.config/openbox/autostart <<CONF
xset s off; xset -dpms; xset s noblank
unclutter -idle 0 &
$APP/deploy/kiosk.sh &
CONF
cat > /home/kiosk/.bash_profile <<'CONF'
[ -z "$DISPLAY" ] && [ "$(tty)" = /dev/tty1 ] && exec startx /usr/bin/openbox-session -- -nocursor -s 0 -dpms
CONF
chown -R kiosk:kiosk /home/kiosk

echo "Installed. Reboot to start in scoring mode: sudo reboot"
