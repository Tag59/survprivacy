"""Baseline hazard of a proportional hazards model, exact or smoothed.

The two classes stand for two levels of attacker access: the exact dates stored in a
fitted model, or a curve published on a coarse grid that no longer reveals them.
"""

import numpy as np
from numpy.typing import ArrayLike


class BaselineHazard:
    """Step function: the cumulative hazard rises by ``jumps[k]`` at ``times[k]``."""

    def __init__(self, times: ArrayLike, jumps: ArrayLike) -> None:
        self.times = np.asarray(times, dtype=float)
        self.jumps = np.asarray(jumps, dtype=float)
        if self.times.shape != self.jumps.shape or np.any(np.diff(self.times) <= 0):
            raise ValueError("times must be strictly increasing, with one jump each")

    def cumulative(self, time: ArrayLike) -> np.ndarray:
        steps = np.concatenate([[0.0], np.cumsum(self.jumps)])
        return steps[np.searchsorted(self.times, time, side="right")]

    def smooth(self, knots: ArrayLike) -> "SmoothedBaseline":
        """Keep the cumulative hazard at ``knots`` only.

        Choose the knots without looking at the training set, or they leak too.
        """
        return SmoothedBaseline(knots, self.cumulative(knots))


class SmoothedBaseline:
    """Cumulative hazard known at a few knots and linear in between."""

    def __init__(self, knots: ArrayLike, values: ArrayLike) -> None:
        self.knots = np.asarray(knots, dtype=float)
        self.values = np.asarray(values, dtype=float)
        if len(self.knots) < 2 or np.any(np.diff(self.knots) <= 0):
            raise ValueError("at least two strictly increasing knots are needed")
        slopes = np.diff(self.values) / np.diff(self.knots)
        if not np.any(slopes > 0):
            raise ValueError("no death between the first and the last knot")
        # An interval without training deaths would give log(0): use the lowest
        # positive slope instead of declaring a death there impossible.
        self._slopes = np.where(slopes > 0, slopes, slopes[slopes > 0].min())

    def cumulative(self, time: ArrayLike) -> np.ndarray:
        return np.interp(time, self.knots, self.values)

    def hazard(self, time: ArrayLike) -> np.ndarray:
        interval = np.searchsorted(self.knots, time, side="left") - 1
        return self._slopes[np.clip(interval, 0, len(self._slopes) - 1)]
