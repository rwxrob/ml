#!/usr/bin/env bash
# Creates ./.venv with AMD's ROCm build of PyTorch for the RX 9070 XT
# (gfx1201). Everything stays in this directory; no sudo required.
set -euo pipefail
cd "$(dirname "$0")"

index=https://stable.repo.amd.com/rocm/whl-next/
rocm=10.2.0
torch=2.15.0
gpu=gfx1201

if [[ ! -x .venv/bin/pip ]]; then
  # Ubuntu ships python3 without ensurepip, so bootstrap pip by hand.
  python3 -m venv --without-pip .venv
  curl -fsSL https://bootstrap.pypa.io/get-pip.py | .venv/bin/python
fi

.venv/bin/pip install --index-url "$index" \
  "rocm[libraries,device-$gpu]==$rocm" \
  "torch[device-$gpu]==$torch+rocm$rocm" \
  numpy

echo
if ! .venv/bin/python -c 'import torch' 2>/dev/null; then
  echo "torch needs some system libraries. Run:"
  echo "  sudo apt install libatomic1 libgomp1 libquadmath0"
fi
echo "Done. Now run: .venv/bin/python gputest.py"
