# Attribution and licenses

This repository contains a reproduction of results from:

1. M. Raissi, P. Perdikaris, G. E. Karniadakis,
   "Physics-informed neural networks: A deep learning framework for solving
   forward and inverse problems involving nonlinear partial differential
   equations", *Journal of Computational Physics* 378 (2019), 686--707.
   DOI: <https://doi.org/10.1016/j.jcp.2018.10.045>

2. R. Akbarian Bafghi and M. Raissi,
   "PINNs-Torch: Enhancing Speed and Usability of Physics-Informed Neural
   Networks with PyTorch", DLDE III at NeurIPS 2023.
   <https://openreview.net/forum?id=nl1ZzdHpab>

The upstream code vendored under `upstream/pinns-torch/` is a snapshot of
[`rezaakb/pinns-torch`](https://github.com/rezaakb/pinns-torch) at commit
`372f10b74dbb571c40a58782039a053f83850218` (snapshot date 2026-12-17).
It is distributed under the BSD 3-Clause License; the original `LICENSE` file
is kept at `upstream/pinns-torch/LICENSE`. The archive used for the snapshot
is kept at `upstream/pinns-torch-372f10b.tar.gz`.

The reference data file `burgers_shock.mat` is downloaded by
`scripts/download_data.py` from the original
[`maziarraissi/PINNs`](https://github.com/maziarraissi/PINNs) repository
(`appendix/Data/burgers_shock.mat`). It is not redistributed in this
repository.

Our original scripts, reports, and generated figures are released under the
MIT License (see `LICENSE`). The vendored upstream code remains subject to its
BSD 3-Clause License.
