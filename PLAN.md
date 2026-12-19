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
 ┌──────────── Raspberry Pi (dart-app-autoscore) ─────────┐
 │ cameras → detect darts → visit of 3 darts               │
 │ 7" screen: room code, who's throwing, darts, remaining  │
 └──────┬───────────────────────────────────▲──────────────┘
        │ HTTPS POST (session token):       │ game context: game type, format,
        │ live darts + completed visit      │ who's up next, remaining, legs
        ▼                                   │
 ┌──────────── SGOR+ app (dart-app) ─────────┴─────────────┐
 │ /api/scorer/* → checks session → Pusher relay           │
 │ binds a room code to a game; owns all scoring rules     │
 └──────┬──────────────────────────────────────────────────┘
        │ Pusher (already used for the match display)
        ▼
 ┌──────────── Dart tracker in the browser ────────────────┐
 │ shows the 3 darts → confirm or tap to fix → existing    │
 │ round save → broadcasts the next game context           │
 └─────────────────────────────────────────────────────────┘
```

**Why go through the SGOR+ server rather than straight from the Pi to the browser:**
- **HTTPS blocks the local route.** The app is served over HTTPS, and browsers block an HTTPS page from opening plain `ws://` connections to a Pi on the local network. Getting a trusted certificate onto a Pi is painful.
- **Pusher is already there.** The app already uses it to drive the match display, so the pattern exists.
- **Latency is fine.** A cloud round trip adds roughly 100–300 ms, well inside the 1-second target.
- **Accounts are handled.** Sessions, permissions and auth all stay in one place.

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

### Screen UI: web page, not a native app

The screen is a local web page in kiosk Chromium, not Tkinter:
- **Touch:** big buttons and an on-screen keyboard are easy on a 7" touchscreen.
- **Calibration:** the live camera view is a simple image stream from the Pi.
- **Phone access:** the same page works from a phone on the same Wi-Fi.
- **Style:** it can match SGOR+.

If Chromium's memory (~350 MB) is too much for the 2 GB Pi, switch the browser to **Cog (WPE WebKit)**, a lighter kiosk browser, and keep the same page. The scoring pipeline is separate Python code and doesn't care which browser runs the screen.

### Screens

| Screen | When | Shows |
|---|---|---|
| **Starting up** | Boot | Logo, camera and calibration checks |
| **Wi-Fi setup** | No connection about 20 s after boot, or from the menu | Nearby networks → tap → on-screen keyboard. "Set up from phone" option. "Play offline". |
| **Ready** | Online, no game linked | Large room code (`K7QF`) and a QR code; device name; health pills |
| **In game** | Linked to an SGOR+ game | Game type and format, who's throwing and who's next, remaining for each side, legs, checkout hint, the 3 darts of this visit |
| **Practice** | Offline, or "Play here" | Standalone 501 scored on the Pi; results queued to send when online |
| **Calibrate** | Menu | Lens and board calibration with the live camera view |

### Wi-Fi setup

- **On the Pi:** if there's no network about 20 s after boot, the Wi-Fi screen appears. Networks are scanned and joined through NetworkManager (`nmcli`, standard on Raspberry Pi OS Bookworm). A polkit rule lets the `autoscore` user manage Wi-Fi without root.
- **From a phone:** "Set up from phone" switches the Pi into a hotspot, `Autoscore-Setup`, and shows a QR code to join it. The phone opens a setup page to choose the venue network, then the Pi switches back. The Pi 4 has one Wi-Fi radio, so it is either a hotspot or a normal client, not both.
- **Fallbacks:** a network cable always works, and "Play offline" goes straight to practice.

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
│   ├── sgor_client.py       # registration, room code, context, event POST with retry
│   ├── session.py           # session state: game context, visit closing (checkout/bust)
│   ├── wifi.py              # nmcli scan/join, setup hotspot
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

The two directions:
- **SGOR+ → Pi: game context.** Who's throwing, who's next, game type, format and remaining scores, so the Pi screen can show it and close a visit at the right moment.
- **Pi → SGOR+: darts.** Each dart as it lands, shown immediately in the tracker, then the **complete visit with all three darts** (fewer on a checkout or bust).
- **SGOR+ → Pi: corrections.** The scorer can fix any dart in the tracker at any time during the visit. The Pi applies the fix, so its screen, its checkout/bust logic and the final visit all use the corrected value.

SGOR+ stays the authority on scoring. The Pi uses the context to *display* and to know when a visit has ended; the tracker validates and saves.

### Device registration (once, automatic)

On first boot, the Pi calls `POST /api/scorer/register` with its name and gets a device id and **device token**. The token is stored on the Pi only; the server keeps a hash.
- **Who can register:** anyone. That's safe because a device can't send anything into a game until a signed-in user links it with the room code.
- **Optional claiming:** a captain can claim a device for their team in **Settings → Auto scorers** (rename, revoke, see online status). Claimed boards are offered for one-tap connect in the tracker.

### Linking a game: room code

1. **Code:** when the Pi is ready, it calls `POST /api/scorer/sessions` and shows the returned **room code** (4 characters from `A–Z` without I and O, plus `2–9`) and a QR code. The QR code points to `https://<sgor>/scorer/join?code=K7QF`.
2. **Join:** in the dart tracker, the scorer taps **Connect autoscore** and types or scans the code. SGOR+ checks the user is signed in and allowed to score that game, then binds the session to the game (or practice game).
3. **Confirm:** the Pi receives the session (it polls `GET /api/scorer/sessions/current` every 2 s while showing the code) and switches to the In game screen.
4. **End:** the session ends when the game is saved, someone taps **End session** on either side, or after 30 minutes with no darts. The Pi then shows a new code.

Rules:
- One live session per board, and one board per game.
- Codes expire after 10 minutes if unused.
- A board at an away venue can be used by either team: the code proves you're standing at the board.

### Game context (SGOR+ → Pi)

Sent when the session starts and after every saved visit. The Pi listens on Pusher channel `private-scorer-{sessionId}`, using the Python Pusher client with channel auth from its session token, with polling as a fallback.

```json
{
  "type": "context",
  "sessionId": "s_19ab",
  "gameId": 412,
  "game": {
    "kind": "fixture",
    "gameType": "Singles",
    "startScore": 501,
    "doubleOut": true,
    "bestOfLegs": 3,
    "homeTeam": "Red Lion A",
    "awayTeam": "Kings Arms"
  },
  "legs": { "current": 2, "home": 1, "away": 0 },
  "remaining": { "home": 140, "away": 261 },
  "throwing": { "side": "home", "playerId": 31, "name": "Dave Smith", "visitNumber": 7 },
  "next": { "side": "away", "playerId": 44, "name": "Rob Cross" },
  "players": {
    "home": [{ "id": 31, "name": "Dave Smith", "nickname": "Smudger" }],
    "away": [{ "id": 44, "name": "Rob Cross", "nickname": null }]
  },
  "status": "in_play"
}
```

- **`status`:** `in_play`, `leg_won` (with the next-leg countdown), or `game_over`.
- **`kind`:** `fixture`, `practice` or `tournament`.
- **Doubles and team games:** `throwing` and `next` already name the individual player, and `players` lists everyone on each side.
- **Use on the Pi:** it shows who's up and their checkout route. It closes the visit early on a checkout (remaining reaches 0 on a double) or a bust (below 2, or exactly 0 not on a double), so it doesn't wait for a third dart.

### Darts (Pi → SGOR+)

`POST /api/scorer/events`, with `Authorization: Bearer <device token>` and the `sessionId`. Every event has a `seq` so retries and out-of-order delivery are harmless.

**Live dart** (shown in the tracker straight away):

```json
{ "type": "dart", "sessionId": "s_19ab", "seq": 1042, "visitId": "v_88", "visitNumber": 7,
  "dart": { "index": 2, "segment": 20, "multiplier": 3, "score": 60,
            "x": 0.012, "y": 0.601, "confidence": 0.93 } }
```

**Visit** (the authoritative one, sent when the darts are pulled out, or on a checkout or bust):

```json
{
  "type": "visit",
  "sessionId": "s_19ab",
  "seq": 1044,
  "visitId": "v_88",
  "visitNumber": 7,
  "playerId": 31,
  "side": "home",
  "darts": [
    { "index": 1, "segment": 20, "multiplier": 3, "score": 60, "confidence": 0.97 },
    { "index": 2, "segment": 20, "multiplier": 3, "score": 60, "confidence": 0.93 },
    { "index": 3, "segment": 5,  "multiplier": 1, "score": 5,  "confidence": 0.62, "nearWire": true }
  ],
  "total": 125,
  "endedBy": "takeout",
  "dartsAtDouble": 0
}
```

- **Segments:** `segment` is 1–20, 25 for the bull area, or 0 for a miss (multiplier 0). Outer bull is 25×1; the bull is 25×2, so it counts as a double.
- **`endedBy`:** `takeout`, `checkout` (1–3 darts), `bust`, or `manual` (someone tapped Next on the Pi).
- **`dartsAtDouble`:** the darts thrown while on a finish at a double. The Pi can count these because it has the remaining score from the context.
- **Echo check:** `playerId` and `visitNumber` repeat what the context said. If the tracker has moved on (for example, a manual entry), it rejects the visit and the Pi resyncs from the next context.

Other events:

| `type` | Meaning |
|---|---|
| `bounce` | The dart with this `index` fell out: it scores 0 but still counts as thrown |
| `correction` | SGOR+ → Pi when the user fixes a dart (see below) |
| `status` | Heartbeat every 10 s: cameras, calibration age, temperature, memory |

### Corrections (SGOR+ → Pi)

The tracker shows each dart as a chip the moment it lands. Tapping a chip opens a quick picker: single, double or treble, segment, bull, miss. The fix is sent at once:

```json
{ "type": "correction", "sessionId": "s_19ab", "visitId": "v_88", "index": 3,
  "segment": 20, "multiplier": 1, "by": "user" }
```

When the Pi receives it:
- **Updates the visit:** it changes that dart in the current visit, and the screen highlights it as corrected.
- **Re-checks the visit end:** checkout and bust are recalculated. A correction that turns a dart into a checkout ends the visit; one that undoes a bust reopens it, if fewer than 3 darts have been thrown.
- **Keeps training data:** it saves that dart's frames with the corrected label (milestone 5).
- **Includes it in the visit:** the final visit carries the corrected value with `"corrected": true` on that dart.

Corrections are also allowed **after** the visit has been sent, until the tracker saves the round. The tracker applies them locally and sends them to the Pi for training only.

A missed dart can be added from the tracker (the 4th chip slot appears when fewer than 3 were detected). A phantom dart can be removed, which the Pi treats as "not thrown". These use the same correction message, with `"action": "add"` or `"action": "remove"`.

### Tracker behaviour

- **Connect:** **Connect autoscore** takes a room code (or offers your team's claimed boards).
- **Live darts:** they fill 3 chips for the player who's throwing, one by one as they land, with the running total and the remaining score. Low-confidence or near-wire darts are highlighted.
- **Correct at any time:** tap a chip to fix, add or remove a dart during or after the visit (see Corrections).
- **Visit arrives:** the tracker shows the total with the 3 darts.
  - **Confirm:** tap Confirm, or it auto-confirms after a short delay (a setting, default 3 s) when every dart is high-confidence.
  - **Fix:** tap a chip to correct it; the visit total updates and the auto-confirm timer restarts.
- **Saving:** confirming saves through the existing round-entry path, fills darts-at-double and checkout darts automatically, then broadcasts the next context.
- **Manual fallback:** typing a score still works at any time. A manual entry for a visit makes the tracker ignore the Pi's visit for it.

---

## 7. App-side changes (dart-app)

Built on the dart-app branch `autoscore-api`. The **source of truth for every message** is [`lib/autoscore/contract.ts`](https://github.com/DoddersAnton/dart-app/blob/autoscore-api/lib/autoscore/contract.ts) (Zod schemas). The Pi's Python models must match it.

### Device endpoints (Pi → SGOR+)

All return JSON. Every endpoint except `register` needs `Authorization: Bearer <device token>`.

| Method and path | Body | Returns | Notes |
|---|---|---|---|
| `POST /api/scorer/register` | `{ name }` | `{ deviceId, name, token }` | First boot only. The token is shown once; store it in `config/device-token`. |
| `POST /api/scorer/sessions` | — | Session (below) | New room code; ends any session the device had open |
| `GET /api/scorer/sessions/current` | — | `{ session: Session \| null }` | Poll every 2 s while showing the code. Once `status` is `active`, includes the latest `context`. |
| `POST /api/scorer/sessions/end` | `{ sessionId }` | `{ ok }` | "End session" on the Pi |
| `POST /api/scorer/events` | `dart`, `bounce`, `visit` or `status` event | `{ ok }` or `{ ok, duplicate: true }` | `409` if the session isn't active. Show the room code again. |
| `POST /api/pusher/auth` | form: `socket_id`, `channel_name` | Pusher auth | For the Pi's Pusher client (pysher `auth_endpoint`, with the bearer header) |

**Session object:** `{ sessionId, status: "waiting" | "active" | "ended", code, codeExpiresAt, joinUrl, channel, context }`.

**Errors:** `400` bad message (with the reason), `401` unknown or disabled device, `404` unknown session, `409` session not active, `500` server error. Each comes as `{ error }`.

### Realtime (Pusher)

One private channel per session, `private-autoscore-{sessionId}`. Both the Pi and the tracker subscribe.

| Event | Direction | Payload |
|---|---|---|
| `dart`, `bounce`, `visit` | Pi → tracker (via `/events`) | The event without `sessionId` |
| `context` | Tracker → Pi | Game context |
| `correction` | Tracker → Pi | `{ action: "set" \| "add" \| "remove", visitId, index, hit?, by: "user" }` |
| `session` | Either way | `{ status: "active", target, deviceName }` or `{ status: "ended", reason }` |

Realtime is best-effort. If the Pi misses a `context`, polling `/sessions/current` returns the latest one.

### Tracker side

| Piece | What it does |
|---|---|
| `server/actions/autoscore.ts` | `joinScorerSession(code, target)` (signed in, must be allowed to score that game; one board per game), `publishScorerContext`, `sendScorerCorrection`, `endScorerSession`, `getScorerSessionFor` (reconnect after reload) |
| `hooks/use-auto-scorer.ts` | `connect(code)`, live `darts`, `correct(index, hit \| null)`, `visit`, `clearVisit()`, `publishContext()`, `disconnect()` |
| Targets | Fixture games, practice games, tournament matches |

### Database

Migration `0036` adds two tables:
- **`scorer_devices`:** name, token hash, optional team, enabled, latest status, last seen.
- **`scorer_sessions`:** UUID id, device, room code and expiry, status, the linked game / practice game / tournament match, the joining user, latest context, `last_seq`, timestamps.

### Still to do on the app side

- **Tracker UI:** Connect autoscore (code entry and QR scan), dart chips with the correction picker, visit confirm with auto-confirm, building the context from tracker state, and hooking up practice and tournament scoring.
- **`/scorer/join` page:** the QR code target.
- **Settings → Auto scorers:** claim, rename, disable boards.
- **Rate limiting:** for `/register`, `/events` and code attempts. This needs a shared store (for example Upstash) on Vercel.

---

## 8. Milestones

| # | Milestone | Done when |
|---|---|---|
| 0 | **Hardware rig** | 3 USB cameras mounted with a ring light; the Pi 4 captures all three at 640×480 and ≥ 10 fps, synchronised to within 100 ms, with the kiosk screen running and memory under 1.6 GB |
| 1 | **Single-camera prototype** | Detects a dart landing and a takeout reliably; logs the tip pixel position |
| 2 | **Board mapping and scoring** | Calibration UI works; `geometry.py` unit-tested against known points; ≥ 85% accuracy with 1 camera |
| 3 | **Multi-camera fusion** | Line intersection across 3 cameras; confidence score; ≥ 95% accuracy on a 500-dart test set; bounce-outs handled |
| 4 | **SGOR+ integration** | ✅ API and contract (dart-app `autoscore-api`). Then: registration, room code, game context on the Pi screen, visit events, tracker confirm/fix; a full 501 leg scored with no typing; manual fallback tested |
| 5 | **Learning loop** | Corrections saved with frames; `evaluate.py` produces an accuracy report; groundwork for an optional ML model |
| 6 | **Venue-ready** | Wi-Fi setup on screen and from a phone; boots to scoring in < 60 s; auto-reconnect; offline queue; health shown in SGOR+; 3-hour soak test with no restart or throttling |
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
| Venue Wi-Fi drops | Events queue on the Pi and retry with `seq`; the tracker falls back to manual; Wi-Fi screen to reconnect |
| Pi and tracker disagree on whose throw | `playerId` and `visitNumber` echo check; the tracker rejects mismatches and the Pi resyncs from the next context |
| Someone guesses a room code | 4 characters from 32 symbols (~1M combinations), 10-minute expiry, sign-in required, per-user attempt limits |
| Pi 4 overheating or running out of memory | Fan case; temperature and memory in the heartbeat; lower frame rate if throttling; Pi 5 as the upgrade path |
| Cameras browning out on USB power | Powered USB hub |
| Token leak | Token hashed on the server; device can be revoked; scoped to one team; rate limits |

---

## 11. Decisions so far

- **Hardware:** Pi 4 (2 GB) to start, 7" screen, Camera v2 reserved for player capture, 3 × OV2710 USB scoring cameras.
- **Start-up:** boots straight into scoring mode (kiosk).
- **Standalone:** yes. The Pi scores practice on its own screen when SGOR+ isn't connected.
- **Boards:** one board per Pi.
- **Screen:** web page in kiosk Chromium (Cog as a lighter fallback), not Tkinter.
- **Wi-Fi:** on-screen setup, phone hotspot setup, or play offline.
- **Linking:** room code and QR code per session; device registration is automatic, and team claiming is optional.
- **Context:** SGOR+ sends game type, format, who's throwing and next, remaining and legs. The Pi returns each complete visit with all three darts.
- **Live darts and corrections:** SGOR+ shows each dart as it lands, and the scorer can fix, add or remove darts at any time during the visit. Fixes go back to the Pi.

## 12. Open questions

1. **OV2710 lens:** check the field of view each camera needs at its mounting distance. Wide (fisheye) lenses need lens-distortion calibration as well as the board mapping.
2. **Player capture:** is the Camera v2 for identifying who's throwing, or for photos and highlights? This decides whether a Pi 5 is needed.
3. **Repo visibility:** public or private? Captured frames from venues should stay out of the repo either way (`recordings/` is gitignored).
