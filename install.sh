#!/usr/bin/env bash
# Installs everything needed to train and benchmark the networks in a local virtual environment.
# Usage: ./install.sh [cpu|cu126]   (default: cu126 if nvidia-smi is found, else cpu)
set -euo pipefail
cd "$(dirname "$0")"

if command -v apt-get >/dev/null; then
  sudo apt-get update
  xargs -a apt-packages.txt sudo apt-get install -y
fi

python3 -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10 or newer is required"'
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

TARGET="${1:-$(command -v nvidia-smi >/dev/null && echo cu126 || echo cpu)}"
pip install torch torchvision --index-url "https://download.pytorch.org/whl/${TARGET}"
pip install -r requirements.txt pytest

python -m pytest -q tests
echo "Done. Activate with: source .venv/bin/activate"
