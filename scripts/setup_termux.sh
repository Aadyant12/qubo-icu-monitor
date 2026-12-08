#!/data/data/com.termux/files/usr/bin/bash
# One-shot setup script for running Qubo ICU Backup Monitor natively in Android Termux (F-Droid).
# Zero PRoot, zero MediaPipe compilation — uses native Termux OpenCV/NumPy/FFmpeg + Gemini verification.

set -euo pipefail

echo "=== 1. Upgrading base Termux packages & installing Python, FFmpeg, OpenCV, NumPy, Pillow ==="
pkg update -y
pkg upgrade -y -o Dpkg::Options::="--force-confold"
pkg install -y x11-repo
pkg update -y
pkg install -y python ffmpeg python-numpy python-pillow python-cryptography dbus opencv opencv-python

echo "=== 2. Creating virtualenv inheriting Termux system packages ==="
python -m venv --system-site-packages .venv

echo "=== 3. Installing lightweight Python dependencies (using prebuilt Termux wheels) ==="
.venv/bin/pip install --upgrade pip
.venv/bin/pip install --extra-index-url https://termux-user-repository.github.io/pypi/ -r requirements-termux.txt

echo ""
echo "=== Setup complete! ==="
echo "Next steps on your Android phone:"
echo "  1. Keep CPU awake:  termux-wake-lock"
echo "  2. Log in to Qubo (or copy ~/.qubopy_session.json from your Mac):"
echo "     .venv/bin/qubopy login --email <your-email> --device-name ICU-Android"
echo "  3. Copy your .env file into this folder."
echo "  4. Start monitoring:"
echo "     .venv/bin/python -m src.main"
