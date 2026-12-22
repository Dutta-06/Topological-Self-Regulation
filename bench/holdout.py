"""A slice of the training set kept away from the weights, for edit tests.

The calibrated and budget-free controllers decide each edit from loss changes
measured on data. Measured on batches the weights are trained on, extra
capacity nearly always lowers the loss, so the measurement would approve
growth without limit. `split_holdout` removes `n` training examples from the
training loader and serves them, shuffled and through the same training
transform, as an endless stream of batches for those tests only.

The held-out examples never reach the optimizer, so an online run with a
hold-out trains on n fewer examples than its retrain (C2) and its baselines,
which use the full training set. That handicap is on the method, not on what
it is compared with.
"""

from typing import Iterator, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Subset


def split_holdout(train_loader: DataLoader, n: int, seed: int,
                  batch_size: Optional[int] = None) -> Tuple[DataLoader, DataLoader]:
    """(training loader without the hold-out, loader over the hold-out).

    `batch_size` is the hold-out loader's (default: the training batch size).
    A larger one narrows the confidence interval of every edit measurement."""
    ds = train_loader.dataset
    if not 0 < n < len(ds):
        raise ValueError(f"hold-out of {n} from a training set of {len(ds)}")
    perm = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed)).tolist()
    hold, keep = perm[:n], perm[n:]
    workers = train_loader.num_workers
    train = DataLoader(Subset(ds, keep), batch_size=train_loader.batch_size, shuffle=True,
                       num_workers=workers, pin_memory=train_loader.pin_memory,
                       drop_last=train_loader.drop_last, persistent_workers=workers > 0)
    held = DataLoader(Subset(ds, hold), batch_size=min(batch_size or train_loader.batch_size, n), shuffle=True,
                      num_workers=0, pin_memory=train_loader.pin_memory, drop_last=True)
    return train, held


def endless(loader: DataLoader) -> Iterator:
    while True:
        for batch in loader:
            yield batch
