# Marmousi2 experiments

- [Fixed-order notebook](Marmousi2-Fixed-p2-s2.ipynb): `p=2`, `s=2` throughout, 200 epochs. Run from the repository root or from this directory using the [environment installer](../install_env.sh).
- [Adaptive sigmoid AFM notebook](Marmousi2-AFM-Sigmoid.ipynb): `p=2`, sigmoid continuation from `s=4` toward `s=2`, 200 epochs.

Both notebooks import the loss from [`utils/afm.py`](../utils/afm.py). They load the [processed Marmousi2 P-wave velocity model](../data/mar_big_117_567.bin) and generate a 5 Hz Ricker source and synthetic observations in Deepwave. The code is provided without executed outputs or separately saved source samples.

See the [source and licence](../data/Marmousi2-README.md) for the velocity input.
