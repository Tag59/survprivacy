"""Attack performance at a fixed, low false positive rate."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class OperatingPoint:
    """``tpr`` is None when the sample cannot support the requested FPR."""

    tpr: float | None
    fpr: float
    n_members: int
    n_nonmembers: int


def threshold_at_fpr(nonmembers: ArrayLike, fpr: float) -> float | None:
    """Return the threshold that scores must exceed, or None below 1 / fpr scores."""
    nonmembers = np.asarray(nonmembers)
    # The epsilon absorbs products such as 0.29 * 100 = 28.999999999999996.
    allowed = int(np.floor(fpr * len(nonmembers) + 1e-9))
    if allowed < 1:
        return None
    if allowed >= len(nonmembers):
        return -np.inf
    return float(np.sort(nonmembers)[::-1][allowed])


def tpr_at_fpr(members: ArrayLike, nonmembers: ArrayLike, fpr: float) -> OperatingPoint:
    """Flag scores above a threshold set on non-members, and count flagged members.

    The realised FPR never exceeds ``fpr``, even with ties. With fewer than ``1 / fpr``
    non-members, not even one false positive would be allowed: the result is None
    rather than a number that looks measured.
    """
    members, nonmembers = np.asarray(members), np.asarray(nonmembers)
    threshold = threshold_at_fpr(nonmembers, fpr)
    sizes = {"n_members": len(members), "n_nonmembers": len(nonmembers)}
    if threshold is None or len(members) == 0:
        return OperatingPoint(tpr=None, fpr=0.0, **sizes)
    return OperatingPoint(
        tpr=float((members > threshold).mean()),
        fpr=float((nonmembers > threshold).mean()),
        **sizes,
    )
