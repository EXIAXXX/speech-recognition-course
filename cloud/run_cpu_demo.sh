#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-python3.10}"
if [[ ! -x .venv/bin/python ]]; then
  "$python_bin" -m venv .venv
fi
p=.venv/bin/python
if ! "$p" -c 'import torch, torchaudio; assert torch.__version__.split("+")[0] == "2.4.1"'; then
  "$p" -m pip install torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cpu
fi
"$p" -m pip install -e .
mkdir -p data/models/ecapa
cp -R weights/ecapa/. data/models/ecapa/
CUDA_VISIBLE_DEVICES=-1 exec "$p" -m vqanon.demo_server --checkpoint weights/model.pt --pool weights/speaker_pool.pt --port 8767

