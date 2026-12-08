# Qubo ICU Monitor (`qubo-icu-monitor`)

A pan/tilt-proof, free-tier-friendly AI backup home-ICU monitoring agent for the **Qubo Smart Cam 360**. Runs continuously on **macOS**, **Linux / Raspberry Pi**, or natively on a spare **Android phone via Termux** using local pose/motion & audio detection paired with Gemini Vision verification and instant family alerts.

> **Safety Notice:** This project is strictly a **secondary backup awareness tool** designed to complement an in-person caregiver and a patient monitor's built-in alarms—never use it as a primary medical alarm.

---

## How It Works (Pan/Tilt-Proof & Free-Tier Friendly)

| Feature | Engine | Cost / Quota |
| :--- | :--- | :--- |
| **Prolonged Coughing** | Local **YAMNet** (macOS/Linux) or **NumPy FFT** + Gemini audio check (Android Termux) | **Free** (0 API calls/day on desktop) |
| **Monitor Alarm Beeps** | Local **YAMNet** / **NumPy FFT** tonal detector (also triggers an immediate Gemini vitals read) | **Free** (0 API calls/day on desktop) |
| **Hand-to-Tube Guard** | Local **MediaPipe Pose** (body-relative, pan/tilt-proof) + caregiver-masked bed motion + Gemini 3-frame burst confirmation | **Free** (~5–20 Gemini calls/day only on triggers) |
| **Monitor Vitals (HR / SpO₂ / BP)** | **Gemini Vision** (locates the monitor screen anywhere in frame; refuses to guess unreadable IR night-glare digits) | **Free** (~144 calls/day @ 10-min interval) |
| **Family Alerts** | **ntfy** (iOS/Android push with snapshot photo), **WhatsApp** (CallMeBot), & **macOS desktop** notifications | **Free** |

---

## Quick Start (macOS / Linux)

### 1. Prerequisites
* **Python 3.11+**
* **FFmpeg** (`brew install ffmpeg` on macOS, or `sudo apt install ffmpeg` on Linux)

### 2. Clone & Install Dependencies
```bash
git clone https://github.com/Aadyant12/qubo-icu-monitor.git
cd qubo-icu-monitor

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

### 3. Authenticate with Your Qubo Account
Tokens are cached locally at `~/.qubopy_session.json` (never committed to git):
```bash
# Email account:
.venv/bin/python -m qubopy login --email <your-email> --device-name ICU-Monitor

# Or phone account:
.venv/bin/python -m qubopy login-phone --phone <10-digit-number> --isd +91 --device-name ICU-Monitor
```

Discover your camera's `device_id`:
```bash
.venv/bin/python scripts/test_stream.py --list-only
```

### 4. Configure `.env`
```bash
cp .env.example .env
```

Fill in `.env`:
1. **`QUBO_DEVICE_ID`**: Your camera UUID from step 3 (overrides `camera.device_id` in `config.yaml`).
2. **`GEMINI_API_KEY`**: Free key from [Google AI Studio](https://aistudio.google.com/apikey).
3. **`NTFY_TOPIC`** *(Recommended for snapshot photos + loud urgent alerts)*:
   * Pick a private random topic name (e.g. `qubo-icu-7f9a2c4b8e1d`).
   * Install the free **ntfy** app on iOS/Android and subscribe to that exact topic.
4. **`WHATSAPP_RECIPIENTS`** *(Optional — zero new apps required)*:
   * Each recipient sends `I allow callmebot to send me messages` to **`+34 644 71 98 39`** on WhatsApp to receive an API key.
   * Add comma-separated entries in `.env`:
     `WHATSAPP_RECIPIENTS=+9198xxxxxxxx:123456,+1555xxxxxxx:789012`

### 5. Verify Stream, Detectors, & Alerts
```bash
# Capture a 10s test clip + snapshot from your Qubo camera:
.venv/bin/python scripts/test_stream.py

# Run local Pose, Audio, and optional Gemini Vitals on the captured test footage:
.venv/bin/python scripts/test_detectors.py

# Send a test alert to your configured notification channels:
.venv/bin/python -m src.main --test-alert
```

### 6. Start 24/7 Backup Monitoring
```bash
# Dry-run first (logs locally without sending notifications):
.venv/bin/python -m src.main --dry-run

# Live monitoring:
.venv/bin/python -m src.main
```

### 7. On-Demand Room Check
```bash
.venv/bin/python -m src.main --ask "Is the patient resting comfortably and is a caregiver nearby?"
```

---

## Running on a Spare Android Phone (Termux)

You can run the monitor 24/7 natively on an Android phone using [Termux (F-Droid)](https://f-droid.org/packages/com.termux/) without MediaPipe compilation—the agent automatically switches to lightweight OpenCV motion + pure-NumPy FFT audio with Gemini confirmation:

```bash
bash scripts/setup_termux.sh
termux-wake-lock
.venv/bin/python -m src.main
```

---

## Configuration & Thresholds

All thresholds (`hr_min/max`, `spo2_min`, `bp_sys/dia`, coughing duration, tube-guard dwell time, cooldowns, and daily Gemini request budget) live in [`config.yaml`](config.yaml). Local SQLite logs of vitals and alert history are stored in `data/monitor.db` (gitignored).

---

## Running Tests

```bash
.venv/bin/pytest -v
```
