# AFM-FWI

Code and reproduction materials for **Adaptive Fourier-Weighted Misfit for Robust Multi-Scale Full-Waveform Inversion** by Xingquan Chen and Xingguo Huang (*Geophysical Prospecting*). [Article DOI](https://doi.org/10.1111/1365-2478.70300).

AFM compares normalized seismic traces using a quadratic Fourier discrepancy. The main example uses sigmoid continuation of the weighting order from 4 toward 2. The control holds the weighting order at 2.

## Project structure

| Path | Contents |
| --- | --- |
| [`utils/afm.py`](utils/afm.py) | AFM and fixed-order Fourier misfit, three continuation schedules, and optional observed-trace masking. |
| [`Marmousi2/`](Marmousi2/) | Marmousi2 notebooks and run notes. |
| [`data/`](data/) | Processed synthetic P-wave velocity model and its [source and licence](data/Marmousi2-README.md). |

## Notebooks

| Marmousi2 example | Configuration | Availability |
| --- | --- | --- |
| Adaptive AFM | `p=2`, sigmoid continuation from `s=4` toward `s=2` | [Open notebook](Marmousi2/Marmousi2-AFM-Sigmoid.ipynb) |
| Fixed-order control | `p=2`, `s=2` throughout | [Open notebook](Marmousi2/Marmousi2-Fixed-p2-s2.ipynb) |

The paper denotes the weighting order by `r`; the implementation uses `s`. Both notebooks generate a 5 Hz Ricker source and synthetic observations in Deepwave. Neither needs separately saved source samples or field recordings.

## Getting started

Clone the repository and run the [installation script](install_env.sh) with Bash on Linux or WSL and Python 3.10. It creates an isolated environment with **Deepwave 0.0.20** and **PyTorch 2.5.1**.

```bash
git clone https://github.com/StarrMoonn/AFM-FWI.git
cd AFM-FWI
bash install_env.sh cu124  # NVIDIA GPU with a compatible driver
source .venv-afm/bin/activate
```

Both notebooks use an NVIDIA CUDA GPU. `bash install_env.sh cpu` is available for a CPU-only installation smoke test, not to run the notebooks as written. The script checks a small Deepwave forward and backward pass. This verifies the installation, not the full inversion. Use `AFM_VENV=.venv-afm-cuda` to keep a separate GPU environment if the CPU environment already exists.

## Citation

```bibtex
@article{chen2026afm,
  title   = {Adaptive Fourier-Weighted Misfit for Robust Multi-Scale Full-Waveform Inversion},
  author  = {Chen, Xingquan and Huang, Xingguo},
  journal = {Geophysical Prospecting},
  year    = {2026},
  doi     = {10.1111/1365-2478.70300}
}
```

When reusing the Marmousi2 model, retain its [data attribution and licence](data/Marmousi2-README.md).
