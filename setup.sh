#!/usr/bin/env bash
# setup.sh — One-time setup for Smart Traffic Monitoring System
# Run: bash setup.sh

set -e

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  🚦 Smart Traffic Monitor — Setup"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── System dependencies ────────────────────────────────────────────────────────
echo ""
echo "[1/4] Installing system dependencies …"
sudo apt-get update -qq
sudo apt-get install -y -qq \
  tesseract-ocr \
  tesseract-ocr-eng \
  libgl1 \
  libglib2.0-0 \
  ffmpeg

echo "Tesseract version: $(tesseract --version | head -1)"

# ── Python dependencies ────────────────────────────────────────────────────────
echo ""
echo "[2/4] Installing Python packages …"
pip install --upgrade pip -q
pip install -r requirements.txt -q

# ── Environment file ──────────────────────────────────────────────────────────
echo ""
echo "[3/4] Setting up .env …"
if [ ! -f .env ]; then
  cp .env.example .env
  echo "  ✅ Created .env from template. Edit it to set MONGO_URI and video sources."
else
  echo "  ℹ️  .env already exists — skipping."
fi

# ── Sample video ──────────────────────────────────────────────────────────────
echo ""
echo "[4/4] Creating sample video directory …"
mkdir -p sample_videos
echo "  📂 Put your video files in ./sample_videos/"
echo "     Or set LANE_N_SOURCE=0,1,2,3 in .env for webcams."
echo "     Or set LANE_N_SOURCE=rtsp://... for IP cameras."

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  ✅ Setup complete!"
echo ""
echo "  Next steps:"
echo "    1. Edit .env — set MONGO_URI and video sources"
echo "    2. python main.py"
echo "    3. Open http://localhost:8000 in your browser"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
