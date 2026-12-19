# dart-app-autoscore

Camera-based automatic dart scoring on a Raspberry Pi, for the [SGOR+ dart app](https://github.com/DoddersAnton/dart-app).

The Pi boots straight into scoring mode on a 7" screen. Three USB cameras detect where each dart lands, and the darts are sent to the SGOR+ dart tracker. The tracker still owns the 501 maths, busts, checkouts and saving. See [PLAN.md](PLAN.md) for the design and milestones.

## Status

Initial scaffold:
- **Board geometry and scoring:** [`autoscore/board.py`](autoscore/board.py)
- **Turn state:** [`autoscore/turn.py`](autoscore/turn.py)
- **Screen shell:** the kiosk page, plus the boot-to-scoring install
- **Not built yet:** camera capture and detection (milestone 0 onward)

## Develop on a laptop

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m autoscore.main      # screen at http://127.0.0.1:8080
```

## Install on the Pi

On Raspberry Pi OS Lite (64-bit):

```bash
git clone https://github.com/DoddersAnton/dart-app-autoscore.git
cd dart-app-autoscore
sudo ./deploy/install.sh
sudo reboot                   # comes up in scoring mode
```

Edit `/opt/dart-app-autoscore/config/settings.toml` to set the SGOR+ URL, the device name and the camera devices (`v4l2-ctl --list-devices` lists them).

## Hardware

- **Computer:** Raspberry Pi 4 (2 GB)
- **Screen:** 7" touchscreen
- **Scoring cameras:** 3 × OV2710 USB (UVC, MJPEG)
- **Player camera:** Pi Camera v2, reserved for player capture later
- **Lighting:** LED ring light (essential)
- **Cooling:** fan case
