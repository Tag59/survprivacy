"""Reference Cox proportional hazards model, fitted by lifelines."""

from typing import Self

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from survprivacy.data.cohort import Cohort
from survprivacy.models.baseline import BaselineHazard

_TIME, _EVENT = "__time__", "__event__"


class CoxPH:
    """Cox model with an L2 penalty.

    The small default penalty keeps the fit stable when a rare category has no death in
    the training set. A covariate that is constant in the training set (typically a rare
    category nobody has) carries no information and gets a coefficient of exactly 0.
    """

    def __init__(self, penalizer: float = 0.01) -> None:
        self.penalizer = penalizer
        self._fitter: CoxPHFitter | None = None
        self._covariates: list[str] = []

    def fit(self, cohort: Cohort) -> Self:
        informative = cohort.covariates.loc[:, cohort.covariates.nunique() > 1]
        table = informative.assign(**{_TIME: cohort.time, _EVENT: cohort.event})
        fitter = CoxPHFitter(penalizer=self.penalizer, l1_ratio=0.0)
        fitter.fit(table, duration_col=_TIME, event_col=_EVENT)
        self._fitter, self._covariates = fitter, list(cohort.covariates.columns)
        return self

    @property
    def coefficients(self) -> pd.Series:
        return self._fitted().params_.reindex(self._covariates, fill_value=0.0)

    @property
    def standard_errors(self) -> pd.Series:
        """Standard errors; NaN for covariates that were constant in training."""
        return self._fitted().standard_errors_.reindex(self._covariates)

    @property
    def log_likelihood(self) -> float:
        """Log partial likelihood of the training set at the fitted coefficients."""
        return float(self._fitted().log_likelihood_)

    @property
    def baseline(self) -> BaselineHazard:
        """Baseline hazard exactly as lifelines stores it, for a risk score of 0.

        Its times are every distinct follow-up time of the training set, with a zero
        jump where nobody died.
        """
        stored = self._fitted().baseline_hazard_.iloc[:, 0]
        return BaselineHazard(stored.index.to_numpy(), stored.to_numpy())

    def predict_risk(self, covariates: pd.DataFrame) -> np.ndarray:
        """Return the log partial hazard, centred on the training mean."""
        fitter = self._fitted()
        if missing := sorted(set(self._covariates) - set(covariates.columns)):
            raise ValueError(f"missing covariates: {missing}")
        used = covariates[list(fitter.params_.index)]
        return fitter.predict_log_partial_hazard(used).to_numpy()

    def _fitted(self) -> CoxPHFitter:
        if self._fitter is None:
            raise RuntimeError("call fit() first")
        return self._fitter
