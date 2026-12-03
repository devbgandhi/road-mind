"""Road-graph utilities: load the sensor adjacency matrix and normalise it for graph convolutions.

The adjacency matrix ``A`` is ``[207, 207]``. ``A[i, j]`` is a weight in [0, 1] saying how
strongly sensor ``i`` is connected to sensor ``j`` *along the road network*. DCRNN built it
with a Gaussian kernel of road distance: ``A[i, j] = exp(-dist(i, j)^2 / sigma^2)``, with small
values zeroed. Two sensors 0.5 km apart on the same freeway get a weight near 1; sensors on
different freeways 10 km apart get 0.

Note the matrix is **directed** (not symmetric): road distance from i to j differs from j to i
because freeways are one-way per direction. That is why Graph WaveNet uses both a forward and a
backward transition matrix (traffic waves propagate both downstream and upstream).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Unpickler that only allows the numpy classes needed to rebuild arrays.

    ``pickle.load`` can execute arbitrary code from a malicious file. The DCRNN pickle only
    contains lists, dicts and numpy arrays, so we refuse everything else.
    """

    _ALLOWED = {
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
    }

    def find_class(self, module: str, name: str):  # noqa: ANN201
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"Blocked unsafe pickle global {module}.{name}")
        return super().find_class(module, name)


def load_adjacency(pkl_path: str | Path) -> tuple[list[str], np.ndarray]:
    """Load DCRNN's ``adj_mx.pkl``.

    Returns:
        sensor_ids: list of 207 sensor ID strings, in the row/column order of the matrix.
        adj: ``[N, N]`` float32 weighted adjacency matrix.
    """
    with open(pkl_path, "rb") as f:
        # The file was written by Python 2, so byte strings need latin1 decoding.
        sensor_ids, _id_to_idx, adj = _NumpyOnlyUnpickler(f, encoding="latin1").load()
    sensor_ids = [s.decode() if isinstance(s, bytes) else str(s) for s in sensor_ids]
    return sensor_ids, adj.astype(np.float32)


def row_normalize(adj: np.ndarray) -> np.ndarray:
    """Random-walk normalisation ``P = D^-1 A`` (each row sums to 1).

    Example: if sensor 5 has neighbours 7 (weight 0.9) and 9 (weight 0.3), then after
    normalisation row 5 is {7: 0.75, 9: 0.25}: sensor 5 sends 75% of its signal to sensor 7
    and 25% to sensor 9. A sensor with many neighbours therefore doesn't send out a bigger
    total signal just because it has more edges.
    """
    row_sum = adj.sum(axis=1)
    inv = np.zeros_like(row_sum)
    nonzero = row_sum > 0
    inv[nonzero] = 1.0 / row_sum[nonzero]
    return (adj * inv[:, None]).astype(np.float32)


def transition_matrices(adj: np.ndarray) -> np.ndarray:
    """Forward and backward transition matrices used by Graph WaveNet's diffusion convolution.

    - forward ``P_f = rownorm(A)``: information flows along road direction (downstream).
    - backward ``P_b = rownorm(A^T)``: information flows against road direction (upstream).

    Why both? A crash at sensor 10 slows the sensors *upstream* of it (cars queue backwards),
    while a fast-moving platoon reaches sensors *downstream* first. Using both directions lets
    the model capture both effects.

    Returns:
        ``[2, N, N]`` float32 array.
    """
    return np.stack([row_normalize(adj), row_normalize(adj.T)]).astype(np.float32)
