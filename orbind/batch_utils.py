"""Small shared batch helpers: protein padding without per-slice torch copies."""
from __future__ import annotations

import numpy as np
import torch


def pad_protein_batch(prots, width=None, dtype=np.float32):
    """Pad variable-length per-residue arrays to one tensor.

    Returns `(x, pad)` with `x[B, width, dim]` and `pad[B, width]` True where a
    slot is padding. Building the block in NumPy and calling `torch.from_numpy`
    once avoids the ~1 s/batch per-slice torch copy; the values are identical.
    """
    lengths = [len(p) for p in prots]
    width = int(max(lengths) if width is None else width)
    dim = int(prots[0].shape[-1])
    x = np.zeros((len(prots), width, dim), dtype=dtype)
    pad = np.ones((len(prots), width), dtype=bool)
    for i, p in enumerate(prots):
        n = min(len(p), width)
        x[i, :n] = p[:n]
        pad[i, :n] = False
    return torch.from_numpy(x), torch.from_numpy(pad)


def pad_protein_mask(prots, width=None):
    """The `pad_protein_batch` counterpart for callers that want 1=real."""
    x, pad = pad_protein_batch(prots, width=width)
    return x, (~pad).to(torch.float32)
