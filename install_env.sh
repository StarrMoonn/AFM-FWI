#!/usr/bin/env bash
set -euo pipefail

mode="${1:-cpu}"
case "$mode" in
  cpu) torch_index='https://download.pytorch.org/whl/cpu' ;;
  cu124) torch_index='https://download.pytorch.org/whl/cu124' ;;
  -h|--help) printf '%s\n' 'Usage: bash install_env.sh [cpu|cu124]' 'Optional: PYTHON=python3.10 AFM_VENV=.venv-afm'; exit 0 ;;
  *) printf 'Unknown build: %s (choose cpu or cu124).\n' "$mode" >&2; exit 2 ;;
esac

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
python_cmd="${PYTHON:-python3.10}"
venv="${AFM_VENV:-.venv-afm}"
"$python_cmd" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else "Use Python 3.10 for the pinned environment.")'
if [[ -e "$venv" ]]; then
  printf 'Environment path already exists: %s. Select a new one with AFM_VENV.\n' "$venv" >&2
  exit 1
fi

"$python_cmd" -m venv "$venv"
py="$venv/bin/python"
"$py" -m pip install --index-url "$torch_index" 'torch==2.5.1'
"$py" -m pip install 'deepwave==0.0.20' 'numpy==2.2.6' 'scipy==1.15.2' \
  'matplotlib==3.10.3' 'scikit-image==0.25.2' 'ipykernel==6.29.5' 'nbclient==0.11.0' jupyterlab
"$py" -m pip check

"$py" - "$mode" <<'PY'
import sys
from importlib.metadata import version

import deepwave
import torch
from utils.afm import omega_loss

assert version('deepwave') == '0.0.20' and callable(deepwave.scalar)
if sys.argv[1] == 'cu124' and not torch.cuda.is_available():
    raise SystemExit('CUDA is not visible. Check the NVIDIA driver or install the CPU build in a new environment.')

device = 'cuda' if sys.argv[1] == 'cu124' else 'cpu'
v = torch.full((32, 32), 1500.0, device=device, requires_grad=True)
locations = torch.tensor([[[16, 16]]], device=device)
source = torch.zeros((1, 1, 32), device=device)
source[0, 0, 0] = 1.0
record = deepwave.scalar(v, 10.0, 0.001, source_amplitudes=source,
                         source_locations=locations, receiver_locations=locations,
                         pml_freq=20.0, pml_width=10)[-1]
f = record.permute(2, 0, 1).contiguous()
loss = omega_loss(f, 0.9 * f.detach(), f.shape[0], 0.001, 'linear', theta=1.1, p=2, s=2)
loss.backward()
assert torch.isfinite(loss) and v.grad is not None and torch.isfinite(v.grad).all()
print(f'Verified: Deepwave {version("deepwave")}, PyTorch {torch.__version__}, device={device}')
PY

printf '\nActivate with: source %q\n' "$venv/bin/activate"
