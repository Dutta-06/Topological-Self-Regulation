"""Newborn protection and survival bookkeeping.

The released controller scores a unit for removal from the update after it
is born. A newborn's port is tiny by construction (it opens at a small step
along the measured direction), so both halves of its removal score --
|<u_j, v_j>| and the ||v_j||^2 curvature term -- start near zero and it is
the first unit the next removal takes: 254 births and 153 removals in the
same ResNet-18 group in the archived CIFAR-100 run. Whether growth helps
cannot be read from a run in which births do not survive long enough to train.

`NewbornTracker` keeps one birth step per real unit of every group, in index
order, and mirrors each edit: growth appends, removal deletes. A unit younger
than `protect_steps` is withheld from removal. With `protect_steps = 0`
nothing is protected and the tracker only records lifetimes, which is what
the released arms use so the survival statistics are comparable.
"""

from typing import Dict, List, Optional, Set

ORIGINAL = -1  # birth step of a unit that was in the network from the start


class NewbornTracker:
    def __init__(self, bank, protect_steps: int = 0) -> None:
        self.protect_steps = int(protect_steps)
        self.birth: Dict[int, List[int]] = {t: [ORIGINAL] * h.base_size for t, h in bank.handles.items()}
        self.births = 0
        self.deaths_of_born = 0           # grown units later removed
        self.lifetimes: List[int] = []    # steps lived by each of those

    def record_grow(self, tap: int, step: int) -> None:
        """A candidate was promoted: it is the group's new last real unit."""
        self.birth[tap].append(int(step))
        self.births += 1

    def record_prune(self, tap: int, idx: int, step: Optional[int] = None) -> None:
        born = self.birth[tap].pop(idx)
        if born != ORIGINAL:
            self.deaths_of_born += 1
            if step is not None:
                self.lifetimes.append(int(step) - born)

    def protected(self, step: int) -> Dict[int, Set[int]]:
        """{tap: indices that may not be removed at `step`}."""
        if self.protect_steps <= 0:
            return {}
        out: Dict[int, Set[int]] = {}
        for tap, births in self.birth.items():
            idx = {i for i, b in enumerate(births) if b != ORIGINAL and step - b < self.protect_steps}
            if idx:
                out[tap] = idx
        return out

    def check(self, bank) -> None:
        """Every group's birth list is as long as its real width."""
        for tap, h in bank.handles.items():
            assert len(self.birth[tap]) == h.base_size, (tap, len(self.birth[tap]), h.base_size)

    def stats(self, step: Optional[int] = None) -> dict:
        alive = [b for births in self.birth.values() for b in births if b != ORIGINAL]
        lt = sorted(self.lifetimes)
        return {
            "protect_steps": self.protect_steps,
            "births": self.births,
            "born_removed": self.deaths_of_born,
            "born_alive": len(alive),
            "median_lifetime_of_removed": lt[len(lt) // 2] if lt else None,
            "mean_age_of_alive": (sum(step - b for b in alive) / len(alive)) if (alive and step is not None) else None,
        }
