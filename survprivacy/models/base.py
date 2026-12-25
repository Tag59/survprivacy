"""The interface a survival model must offer to be audited."""

from typing import Protocol, Self, runtime_checkable

import numpy as np
import pandas as pd

from survprivacy.data.cohort import Cohort


@runtime_checkable
class SurvivalModel(Protocol):
    def fit(self, cohort: Cohort) -> Self:
        """Train on the whole cohort and return the model itself."""
        ...

    def predict_risk(self, covariates: pd.DataFrame) -> np.ndarray:
        """Return one score per patient. Higher means death expected earlier."""
        ...
