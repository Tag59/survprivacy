"""Reference Cox proportional hazards model, fitted by lifelines."""

from typing import Self

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from survprivacy.data.cohort import Cohort

_TIME, _EVENT = "__time__", "__event__"


class CoxPH:
    """Cox model with an L2 penalty.

    The small default penalty keeps the fit stable when a rare category has no death in
    the training set.
    """

    def __init__(self, penalizer: float = 0.01) -> None:
        self.penalizer = penalizer
        self._fitter: CoxPHFitter | None = None

    def fit(self, cohort: Cohort) -> Self:
        table = cohort.covariates.assign(**{_TIME: cohort.time, _EVENT: cohort.event})
        self._fitter = CoxPHFitter(penalizer=self.penalizer, l1_ratio=0.0)
        self._fitter.fit(table, duration_col=_TIME, event_col=_EVENT)
        return self

    @property
    def coefficients(self) -> pd.Series:
        return self._fitted().params_

    @property
    def standard_errors(self) -> pd.Series:
        return self._fitted().standard_errors_

    def predict_risk(self, covariates: pd.DataFrame) -> np.ndarray:
        """Return the log partial hazard, centred on the training mean."""
        fitter = self._fitted()
        expected = list(fitter.params_.index)
        if missing := sorted(set(expected) - set(covariates.columns)):
            raise ValueError(f"missing covariates: {missing}")
        return fitter.predict_log_partial_hazard(covariates[expected]).to_numpy()

    def _fitted(self) -> CoxPHFitter:
        if self._fitter is None:
            raise RuntimeError("call fit() first")
        return self._fitter
