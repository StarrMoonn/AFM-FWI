# AFM-FWI

Code and reproduction materials for **Adaptive Fourier-Weighted Misfit for Robust Multi-Scale Full-Waveform Inversion** by Xingquan Chen and Xingguo Huang (*Geophysical Prospecting*). [Article DOI](https://doi.org/10.1111/1365-2478.70300).

AFM compares normalized seismic traces using a quadratic Fourier discrepancy. The main example uses sigmoid continuation of the weighting order from 4 toward 2. The control holds the weighting order at 2.

## Project structure

| Path | Contents |
| --- | --- |
| [`afm.py`](afm.py) | AFM and fixed-order Fourier misfit, three continuation schedules, and optional observed-trace masking. |
| [`Marmousi2/`](Marmousi2/) | Marmousi2 experiment notes and notebook release status. |
| [`data/`](data/) | Processed synthetic P-wave velocity model and its [source and licence](data/Marmousi2-README.md). |

## Notebooks

| Marmousi2 example | Configuration | Availability |
| --- | --- | --- |
| Adaptive AFM | `p=2`, sigmoid continuation from `s=4` toward `s=2` | Not yet included |
| Fixed-order control | `p=2`, `s=2` throughout | Not yet included |

The paper denotes the weighting order by `r`; the implementation uses `s`. The experiment generates its observations by forward modelling; it does not use field recordings.

## Getting started

To use the standalone loss module, clone this repository and install NumPy and PyTorch in your environment. Select a CUDA-enabled PyTorch build if you plan to run the FWI example on a GPU.

```bash
git clone https://github.com/StarrMoonn/AFM-FWI.git
cd AFM-FWI
python -m pip install numpy torch
python -c "from afm import afm, omega_loss"
```

The Marmousi2 notebook run uses **Deepwave 0.0.20**. The import check above only verifies the standalone module; it does not run the inversion.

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
