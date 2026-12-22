"""Side-effect-free forward passes for measuring a structural edit.

A probe asks "what is the loss on this batch if the network were edited like
so?". To be comparable with one another and with the unedited loss, probe
passes must be deterministic and must leave the network as they found it:

  * dropout is switched off for the duration (BatchNorm stays in batch-
    statistics mode, as in the training step the edit is decided for) --
    otherwise two passes over the same batch differ by dropout noise that is
    orders of magnitude larger than one unit's effect;
  * BatchNorm running statistics are restored afterwards, so a batch that is
    probed many times is not counted many times.
"""

from contextlib import contextmanager
from typing import Dict, Iterator, List, Tuple

import torch
import torch.nn as nn

_DROPOUT = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout)
_NORM_BUFFERS = ("running_mean", "running_var", "num_batches_tracked")


@contextmanager
def probe_mode(model: nn.Module) -> Iterator[None]:
    dropouts: List[Tuple[nn.Module, bool]] = []
    saved: List[Tuple[nn.Module, Dict[str, torch.Tensor]]] = []
    for mod in model.modules():
        if isinstance(mod, _DROPOUT):
            dropouts.append((mod, mod.training))
            mod.eval()
        elif isinstance(mod, nn.modules.batchnorm._BatchNorm):
            saved.append((mod, {n: getattr(mod, n).clone() for n in _NORM_BUFFERS
                                if getattr(mod, n, None) is not None}))
    try:
        yield
    finally:
        for mod, was in dropouts:
            mod.train(was)
        for mod, bufs in saved:
            for n, v in bufs.items():
                cur = getattr(mod, n)
                if cur.shape == v.shape:      # an edit inside the block would have resized it
                    cur.copy_(v)

