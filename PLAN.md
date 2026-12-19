# dart-app-autoscore — Plan

A Raspberry Pi with three cameras and a 7" screen that boots straight into scoring mode, detects where each dart lands, and sends it to the SGOR+ dart tracker ([dart-app](https://github.com/DoddersAnton/dart-app)). The scorer only reports *what was hit*. The SGOR+ app still decides the score, busts, checkouts, legs and stats. Nothing about the current scoring rules moves out of the app.

**Repo:** [`dart-app-autoscore`](https://github.com/DoddersAnton/dart-app-autoscore)

---

## 1. Goals

| Goal | Target for v1 |
|---|---|
| Per-dart accuracy (correct segment and multiplier) | ≥ 95% on a test set of ≥ 500 darts |
| Time from dart landing to score showing in the tracker | < 1 second |
| Start-up | Power on → scoring screen in under 60 s, no keyboard or login |
| Setup | Calibrate in under 2 minutes on the 7" touchscreen |
| Works with | League games (dart tracker) and practice games |
| Fallback | Manual entry always works; the scorer never blocks the game |

**Not in v1:** soft-tip boards, multiple boards per Pi, an ML model (see milestone 5), player capture with the Camera v2 (see section 3).

---

## 2. How it fits with SGOR+

```
 ┌──────────── Raspberry Pi (dart-app-autoscore) ────────┐
 │ cameras → detect dart → map to board → dart event      │
 │ 7" screen (kiosk): darts, calibration, health          │
 └───────────────┬────────────────────────────────────────┘
                 │ HTTPS POST (device token)
                 ▼
 ┌──────────── SGOR+ app (dart-app) ─────────────────────┐
 │ /api/scorer/events → checks the token → Pusher relay   │
 │ private-scorer-{deviceId} channel                      │
 └───────────────┬────────────────────────────────────────┘
                 │ Pusher (already used for the display)
                 ▼
 ┌──────────── Dart tracker in the browser ──────────────┐
 │ fills in darts as they land → the scorer confirms or   │
 │ edits → the existing round save does the rest          │
 └────────────────────────────────────────────────────────┘
```

**Why go through the SGOR+ server rather than straight from the Pi to the browser:**
- **HTTPS blocks the local route.** The app is served over HTTPS, and browsers block an HTTPS page from opening plain `ws://` connections to a Pi on the local network. Getting a trusted certificate onto a Pi is painful.
- **Pusher is already there.** The app already uses it to drive the match display, so the pattern exists.
- **Latency is fine.** A cloud round trip adds roughly 100–300 ms, well inside the 1-second target.
- **Accounts are handled.** Device pairing, team ownership and auth all stay in one place.

**Later option:** if the venue has no internet, add a local-network mode in which the Pi serves its own HTTPS page. That is out of scope for v1.

### What stays in the app

- **Rules:** 501 maths, busts, finishing on a double, and leg/game state are already in the dart tracker.
- **Saving:** rounds are still saved through `createGameRounds` / practice rounds.
- **Free stats from per-dart data:** knowing each dart means `homeDartsAtDouble` / `awayDartsAtDouble` and darts used on a checkout can be **filled in automatically**. Today they are entered by hand.

---

## 3. Hardware

| Part | Choice | Notes |
|---|---|---|
| Computer | **Raspberry Pi 4, 2 GB** (have) | Enough for classical CV at the settings below. Upgrade to a Pi 5 only if milestone 3 misses the 1-second target, or for ML/face features. |
| Scoring cameras | **3 × OV2710 USB** (have): UVC, MJPEG output, manual exposure | Must be USB: the Pi 4 has one CSI port and it's taken by the Camera v2. Run at **640×480, 10–15 fps**. Fixed about 120° apart, looking across the board face. |
| Player camera | **Pi Camera v2** on the CSI port (have) | Later development: identifying the thrower or visit photos. Not used in v1, so it costs nothing at runtime. |
| Screen | **7" touchscreen** (have) | Kiosk display: darts as they land, calibration, pairing and health. |
| Lighting | LED ring light around the board | **The biggest single factor in accuracy.** It removes shadows and keeps frames stable. |
| Mount | 3D-printed or ring-light camera brackets | Must not move. Any knock means re-calibrating. |
| Cooling | Heatsink case with fan | The Pi 4 throttles under continuous video without it. |
| Power | Official 15 W USB-C PSU; powered USB hub if the cameras brown out | Three cameras plus the screen is near the Pi 4's USB power budget. |

**Pi 4 (2 GB) budget:**

| Item | Approximate memory |
|---|---|
| OS (Lite, 64-bit) | ~150 MB |
| Scorer with 3 streams at 640×480 | ~300 MB |
| Kiosk Chromium, single renderer, framework-free page | ~350 MB |

That leaves headroom. Check memory and CPU in milestone 0 before going further.

**Assumption:** a steel-tip, regulation-size board.

### Boot to scoring mode

1. **Boot:** Raspberry Pi OS Lite boots with no desktop.
2. **Scorer:** the `autoscore.service` systemd unit starts the scoring pipeline and the local API on `127.0.0.1:8080`, and restarts it if it crashes.
3. **Screen:** the `kiosk` user auto-logs in on tty1, which starts X with openbox and runs `deploy/kiosk.sh`. That waits for the API, then opens Chromium full-screen on the scoring page.
4. **Ready:** the scoring screen shows camera, calibration and pairing status, and darts as they land.
5. **Offline:** if SGOR+ can't be reached, the Pi keeps scoring on its own screen (standalone practice) and queues events to send when the connection returns.

`deploy/install.sh` sets all of this up on a fresh SD card.

---

## 4. Detection approach (v1: classical computer vision)

Each camera watches the board from the side, near the surface. A dart shows up as a new thin object crossing the board plane.

1. **Wait for a still board.** Keep a background frame per camera and update it while nothing changes.
2. **Detect the change.** Compare each frame to the background. A blob that appears and then stays still for about 150 ms is a candidate dart, which filters out the hand and arm.
3. **Find the tip.** In each camera, find where the dart meets the board surface: the lowest point of the blob along that camera's calibrated surface line.
4. **Map to the board.** Each camera gives a line of possible board positions. With 2–3 cameras, intersect them and take the best fit to get one (x, y) on the board face. A single camera can still estimate a position with a calibration homography, but less accurately.
5. **Score it.** Convert (x, y) to polar coordinates, rotated so 20 is at the top, then look up the regulation radii and the 20-segment order to get segment and multiplier.
6. **Rate confidence.** Use how well the cameras agree and how close the dart is to a wire. Darts within about 1.5 mm of a wire, or where the cameras disagree, are flagged *low confidence*, and the tracker highlights them for the user to check.
7. **Detect darts being pulled out.** A large change that leaves the board clear means a takeout, which ends the turn. A dart that disappears without a takeout means a bounce-out, which removes that dart.

### Calibration (on the 7" screen)

- **Board mapping:** for each camera, the user taps 4 known points: the outer double wire at 20, 6, 3 and 11. This gives a homography from that camera's view to the ideal board. It can later be auto-detected from the double and treble rings.
- **Surface line:** for each camera, the user taps along where the board face meets the background.
- **Check:** throw (or place) 3 darts and confirm each reads correctly before saving.
- **Storage:** calibration is saved to `config/calibration.json`, with a timestamp and a camera serial for each view.

### Why not ML first

There is no labelled dataset yet. Classical CV with good lighting and 3 cameras can reach the target, and it is debuggable. Phase 5 uses the corrections people make in the app as free labelled data to train a model later.

---

## 5. Software (Pi)

- **Language:** Python 3.11+
- **Vision:** OpenCV and NumPy from apt (prebuilt for the Pi), with V4L2 for the USB cameras; `picamera2` for the Camera v2 later
- **Service:** FastAPI (screen UI and health), plus an async event sender to SGOR+
- **Screen:** one framework-free HTML page in kiosk Chromium
- **Runs as:** a systemd service that starts on boot and restarts on crash
- **Packaging:** `deploy/install.sh` on Raspberry Pi OS Lite (64-bit)

### Repo layout

```
dart-app-autoscore/
├── README.md
├── PLAN.md                  ← this document
├── pyproject.toml
├── autoscore/
│   ├── main.py              # starts the API and screen; pipeline from milestone 1
│   ├── config.py            # settings.toml loader
│   ├── board.py             # ✅ regulation geometry → segment/multiplier, wire distance
│   ├── turn.py              # ✅ per-visit state: 3 darts, bounce, correction, takeout
│   ├── cameras.py           # capture threads, frame sync, exposure lock
│   ├── detect.py            # background model, dart/takeout/bounce detection
│   ├── geometry.py          # homography, line intersection across cameras
│   ├── sgor_client.py       # pairing, token storage, event POST with retry
│   ├── capture/             # Camera v2 player capture (later development)
│   └── web/static/          # 7" kiosk screen
├── config/
│   ├── settings.example.toml
│   └── calibration.json     # created by calibration (gitignored)
├── tools/
│   ├── record.py            # capture labelled throws for the test set
│   └── evaluate.py          # accuracy report against the test set
├── tests/                   # ✅ board + turn tests; replayed recordings later
└── deploy/
    ├── install.sh           # ✅ Pi setup: service, kiosk, auto-login
    ├── autoscore.service
    └── kiosk.sh
```

✅ = in the initial commit.

---

## 6. Contract with SGOR+

### Device pairing

1. In SGOR+, a captain or secretary opens **Settings → Auto scorers → Add device**. The app shows a 6-character pairing code that expires after 10 minutes.
2. On the Pi's 7" screen, they enter the code using the on-screen keypad. The Pi calls `POST /api/scorer/pair` and receives a long-lived **device token**. It is stored on the Pi only; the server keeps a hash.
3. The device then appears in SGOR+ with a name (for example "Red Lion board 1"), its team, last-seen time and online status. It can be revoked at any time.

### Dart events (Pi → SGOR+)

`POST /api/scorer/events`, with `Authorization: Bearer <device token>`:

```json
{
  "deviceId": "dev_7f3a",
  "seq": 1042,
  "sentAt": "2026-12-19T20:14:03.120Z",
  "type": "dart",
  "turnId": "t_88",
  "dart": {
    "index": 1,
    "segment": 20,
    "multiplier": 3,
    "score": 60,
    "x": 0.012, "y": 0.601,
    "confidence": 0.93
  }
}
```

| `type` | Meaning |
|---|---|
| `dart` | A dart landed. `segment` is 1–20, 25 for the bull area, or 0 for a miss (multiplier 0). Outer bull is 25×1; the bull is 25×2, so it counts as a double for checkouts. |
| `bounce` | The dart with this `index` fell out, so remove it. |
| `takeout` | Darts were pulled out, so the turn is over. |
| `correction` | Sent back to the Pi when the user edits a dart (used for training data). |
| `status` | Heartbeat every 10 s: cameras OK, calibration age, temperature. |

- **Coordinates:** `x` and `y` are normalised so the board centre is (0,0) and the outer double wire is radius 1.
- **Duplicates and order:** `seq` lets the app discard duplicates and out-of-order events after retries.

The server checks the token and that the device is enabled, then relays the event on the Pusher private channel `private-scorer-{deviceId}`. It does **not** write rounds itself.

### Tracker behaviour

- **Connecting:** a "Connect auto scorer" control in the dart tracker and in practice games lists the team's online devices.
- **Filling in darts:** each dart fills the next of 3 dart chips for the side that is throwing. Each chip is tappable to correct it, and low-confidence darts are highlighted.
- **Ending the turn:** a takeout, or a manual "Next", submits the visit through the existing round-entry path. Bust and checkout logic is unchanged.
- **Corrections:** editing a chip sends a `correction` back to the Pi, which saves the frames and the corrected label.
- **Manual fallback:** typing a score manually still works at any time. The tracker ignores scorer events for a visit once manual entry has started.

---

## 7. App-side changes (dart-app)

| Area | Change |
|---|---|
| Schema | New `scorer_devices` table: id, team_id, name, token_hash, pairing_code, pairing_expires_at, last_seen_at, enabled, created_at. New migration. |
| API | `app/api/scorer/pair/route.ts`, `app/api/scorer/events/route.ts`, `app/api/pusher/auth/route.ts` (private-channel auth: Clerk user must belong to the device's team) |
| Middleware | Exclude `/api/scorer/*` from Clerk protection; these routes use device tokens instead. |
| Settings | `app/settings/auto-scorers/page.tsx`: list, pair, rename, revoke devices, and show status. |
| Tracker | `components/games/dart-tracker.tsx`: connect control, per-dart chips, automatic darts-at-double and checkout darts. |
| Practice | Same hook-up in `app/practice/[id]`. |
| Shared hook | `hooks/use-auto-scorer.ts`: subscribes to the private channel, keeps turn state, and turns events into chips. |
| Security | Rate-limit events per device (for example 20/s); reject events from revoked or other-team devices; never log tokens. |

---

## 8. Milestones

| # | Milestone | Done when |
|---|---|---|
| 0 | **Hardware rig** | 3 USB cameras mounted with a ring light; the Pi 4 captures all three at 640×480 and ≥ 10 fps, synchronised to within 100 ms, with the kiosk screen running and memory under 1.6 GB |
| 1 | **Single-camera prototype** | Detects a dart landing and a takeout reliably; logs the tip pixel position |
| 2 | **Board mapping and scoring** | Calibration UI works; `geometry.py` unit-tested against known points; ≥ 85% accuracy with 1 camera |
| 3 | **Multi-camera fusion** | Line intersection across 3 cameras; confidence score; ≥ 95% accuracy on a 500-dart test set; bounce-outs handled |
| 4 | **SGOR+ integration** | Pairing, events API, Pusher relay, tracker chips; a full 501 leg scored with no typing; manual fallback tested |
| 5 | **Learning loop** | Corrections saved with frames; `evaluate.py` produces an accuracy report; groundwork for an optional ML model |
| 6 | **Venue-ready** | Boots to scoring in < 60 s; auto-reconnect; offline queue; health shown in SGOR+; 3-hour soak test with no restart or throttling |
| 7 | **Player capture (later)** | Camera v2 identifies or photographs the thrower; likely needs a Pi 5 |

Milestones 0–3 need nothing from SGOR+ and can be built and tested on their own. Milestone 4 is the first point where the two repos meet.

---

## 9. Testing

- **Unit tests:** board geometry (every segment boundary, bull and outer bull, rotation) and turn state.
- **Replay tests:** recorded frame sequences with known labels are run through the pipeline in CI, with no cameras needed.
- **Accuracy report:** `tools/evaluate.py` gives per-segment and per-ring accuracy, with a confusion of nearby segments.
- **App tests:** the events API (bad token, revoked device, duplicate `seq`) and the tracker handling out-of-order events.
- **Soak test:** a full league night, with cameras watched for dropouts and temperature.

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| Lighting changes such as pub lights or a moving shadow | Ring light, locked camera exposure, background refreshed only when the board is still |
| Darts hiding each other | 3 cameras at 120°; any camera that can see the tip can still contribute |
| Darts on or near wires | Confidence flag plus one-tap correction in the tracker |
| Board or camera knocked | A quick 3-dart check on start-up; warn in SGOR+ if a check fails |
| Venue Wi-Fi drops | Events queue on the Pi and retry with `seq`; the tracker falls back to manual |
| Pi 4 overheating or running out of memory | Fan case; temperature and memory in the heartbeat; lower frame rate if throttling; Pi 5 as the upgrade path |
| Cameras browning out on USB power | Powered USB hub |
| Token leak | Token hashed on the server; device can be revoked; scoped to one team; rate limits |

---

## 11. Decisions so far

- **Hardware:** Pi 4 (2 GB) to start, 7" screen, Camera v2 reserved for player capture, 3 × OV2710 USB scoring cameras.
- **Start-up:** boots straight into scoring mode (kiosk).
- **Standalone:** yes. The Pi scores practice on its own screen when SGOR+ isn't connected.
- **Boards:** one board per Pi.

## 12. Open questions

1. **OV2710 lens:** check the field of view each camera needs at its mounting distance. Wide (fisheye) lenses need lens-distortion calibration as well as the board mapping.
2. **Player capture:** is the Camera v2 for identifying who's throwing, or for photos and highlights? This decides whether a Pi 5 is needed.
3. **Repo visibility:** public or private? Captured frames from venues should stay out of the repo either way (`recordings/` is gitignored).
