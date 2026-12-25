"""Explicit train/out splits.

"Out" patients are those a model has never seen. An audit is only valid if that is
strictly true, so a split that breaks it cannot be constructed.
"""

from dataclasses import dataclass

import numpy as np

from survprivacy.data.cohort import Cohort


@dataclass(frozen=True)
class Split:
    train_ids: tuple[str, ...]
    out_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for name, ids in (("train", self.train_ids), ("out", self.out_ids)):
            if not ids:
                raise ValueError(f"{name} side is empty")
            if len(set(ids)) != len(ids):
                raise ValueError(f"{name} side has duplicate patients")
        if shared := set(self.train_ids) & set(self.out_ids):
            raise ValueError(f"patients on both sides: {sorted(shared)[:5]}")

    def apply(self, cohort: Cohort) -> tuple[Cohort, Cohort]:
        return cohort.subset(self.train_ids), cohort.subset(self.out_ids)


def random_split(
    cohort: Cohort,
    out_fraction: float = 0.3,
    *,
    seed: int | np.random.SeedSequence,
) -> Split:
    """Split at random, keeping the same event rate on both sides."""
    rng = np.random.default_rng(seed)
    train, out = [], []
    for status in (True, False):
        ids = rng.permutation(cohort.patient_id[cohort.event == status]).tolist()
        cut = round(len(ids) * out_fraction)
        out += ids[:cut]
        train += ids[cut:]
    return Split(train_ids=tuple(train), out_ids=tuple(out))
