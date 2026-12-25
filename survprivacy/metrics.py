"""Predictive performance of survival models."""

import numpy as np
from lifelines.utils import concordance_index

from survprivacy.data.cohort import Cohort


def concordance(cohort: Cohort, risk: np.ndarray) -> float:
    """Harrell's c-index, where a higher ``risk`` should mean an earlier death."""
    return float(concordance_index(cohort.time, -np.asarray(risk), cohort.event))
