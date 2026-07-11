#!/bin/bash
# Double-click this file in Finder to launch the 2D→SBS 3D converter.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$HOME/depth3d-env"
CONVERTER="$SCRIPT_DIR/convert_sbs3d.py"

clear
echo "=============================================="
echo "   2D → SBS 3D Converter  (XREAL One S)"
echo "=============================================="
echo ""

# ── Model selection ─────────────────────────────────────────────────────────
echo "  Depth model  (controls quality vs. speed):"
echo ""
echo "  [1] Small     ~10 fps   faster conversion, acceptable detail"
echo "  [2] Base      ~5 fps    good balance of quality and speed"
echo "  [3] Large     ~2 fps    best edge detail, slowest  ← default"
echo "  [4] DepthPro  slowest   sharpest edges/boundaries (experimental, non-commercial license)"
echo ""
read -rp "  Select [1-4, Enter=Large]: " MODEL_CHOICE
echo ""

case "$MODEL_CHOICE" in
    1) MODEL_ID="depth-anything/Depth-Anything-V2-Small-hf"
       MODEL_LABEL="Small" ;;
    2) MODEL_ID="depth-anything/Depth-Anything-V2-Base-hf"
       MODEL_LABEL="Base" ;;
    4) MODEL_ID="apple/DepthPro-hf"
       MODEL_LABEL="DepthPro" ;;
    *) MODEL_ID="depth-anything/Depth-Anything-V2-Large-hf"
       MODEL_LABEL="Large" ;;
esac

echo "  Using: $MODEL_LABEL ($MODEL_ID)"
echo ""
# ────────────────────────────────────────────────────────────────────────────

# File picker dialog
SOURCE=$(osascript -e 'POSIX path of (choose file with prompt "Select the movie file to convert to SBS 3D:")' 2>/dev/null)

if [ -z "$SOURCE" ]; then
    echo "  No file selected. Exiting."
    echo ""
    read -rp "  Press Enter to close..."
    exit 0
fi

echo "  Selected: $SOURCE"
echo ""

# Activate virtual environment
if [ ! -d "$VENV" ]; then
    echo "  ERROR: Virtual environment not found at $VENV"
    echo "  Please re-run the setup."
    read -rp "  Press Enter to close..."
    exit 1
fi

source "$VENV/bin/activate"

# Run converter — pass model ID as second argument
python3 "$CONVERTER" "$SOURCE" "$MODEL_ID"

echo ""
read -rp "  Press Enter to close this window..."
