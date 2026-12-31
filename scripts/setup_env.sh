#!/usr/bin/env bash
#
# Create the project venv and install PyTorch, SAM 3 and the remaining deps.
#
#   ./scripts/setup_env.sh                    # CPU-only PyTorch (default)
#   TORCH_FLAVOR=cu128 ./scripts/setup_env.sh # PyTorch for CUDA 12.8
#
# Python 3.12+ is required. The script is idempotent and can be re-run.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
TORCH_FLAVOR="${TORCH_FLAVOR:-cpu}"
SAM3_REPO="${SAM3_REPO:-https://github.com/facebookresearch/sam3.git}"
SAM3_COMMIT="${SAM3_COMMIT:-8a0d491a3db545df8ef4a72893a01dbb5de8a33d}"

if [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "==> Creating venv at $VENV_DIR with $PYTHON_BIN"
    "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

VPY="$VENV_DIR/bin/python"
echo "==> Installing pip/build tooling"
"$VPY" -m pip install --quiet --upgrade pip "setuptools<81" wheel

case "$TORCH_FLAVOR" in
    cpu)
        echo "==> Installing PyTorch 2.10.0 (CPU)"
        "$VPY" -m pip install --quiet "torch==2.10.0" "torchvision==0.25.0" \
            --index-url https://download.pytorch.org/whl/cpu
        ;;
    cu128)
        echo "==> Installing PyTorch 2.10.0 (CUDA 12.8)"
        "$VPY" -m pip install --quiet "torch==2.10.0" "torchvision==0.25.0" \
            --index-url https://download.pytorch.org/whl/cu128
        ;;
    *)
        echo "Unknown TORCH_FLAVOR='$TORCH_FLAVOR' (use cpu or cu128)" >&2
        exit 2
        ;;
esac

if [ ! -d "$ROOT/third_party/sam3/.git" ]; then
    echo "==> Cloning SAM 3"
    mkdir -p "$ROOT/third_party"
    git clone --quiet "$SAM3_REPO" "$ROOT/third_party/sam3"
    git -C "$ROOT/third_party/sam3" checkout --quiet "$SAM3_COMMIT"
fi

echo "==> Installing SAM 3 (editable) and Python dependencies"
# --no-deps: SAM 3 pins numpy<2, but Python 3.14 has no numpy<2 wheels. The
# code works with numpy 2.x in the image path, so dependencies are installed
# explicitly from requirements.txt instead.
"$VPY" -m pip install --quiet -e "$ROOT/third_party/sam3" --no-deps
"$VPY" -m pip install --quiet -r "$ROOT/requirements.txt"

echo
echo "Environment is ready: $VPY"
echo
echo "Next steps:"
echo "  1. Accept the gated model license at https://huggingface.co/facebook/sam3"
echo "  2. Authenticate: $VENV_DIR/bin/hf auth login"
echo "     (or export HF_TOKEN=... in the shell that runs inference)"
echo "  3. Edit config.yaml and run:"
echo "       $VENV_DIR/bin/python scripts/run_inference.py"
echo
