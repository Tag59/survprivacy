"""Per-patient membership signals for proportional hazards models.

Notation: ``eta`` risk score, ``d`` death indicator, ``t`` follow-up time, ``H0``
cumulative baseline hazard. A higher signal points towards membership. See
docs/method.md for the reasoning behind each one.
"""

from typing import Protocol

import numpy as np
import pandas as pd

from survprivacy.data.cohort import Cohort
from survprivacy.models.baseline import BaselineHazard, SmoothedBaseline

N_INTERVALS = 5


class AuditableModel(Protocol):
    """What the attacks need: risk scores and the stored baseline hazard."""

    @property
    def baseline(self) -> BaselineHazard: ...

    def predict_risk(self, covariates: pd.DataFrame) -> np.ndarray: ...


def partial_likelihood(
    risk: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    reference_risk: np.ndarray,
    reference_time: np.ndarray,
    *,
    in_reference: bool,
) -> np.ndarray:
    """Contribution to the Cox partial likelihood; exactly 0 for censored patients.

    ``d * (eta - log(sum of exp(eta) over patients still at risk at t))``. The risk set
    comes from the reference, since an attacker does not hold the training set. Patients
    outside the reference are added to their own risk set.
    """
    order = np.argsort(reference_time)
    log_sums = np.logaddexp.accumulate(reference_risk[order][::-1])[::-1]
    log_sums = np.append(log_sums, -np.inf)  # nobody left at risk
    first_at_risk = np.searchsorted(reference_time[order], time, side="left")
    log_at_risk = log_sums[first_at_risk]
    if not in_reference:
        log_at_risk = np.logaddexp(log_at_risk, risk)
    return np.where(event, risk - log_at_risk, 0.0)


def full_likelihood(
    risk: np.ndarray, time: np.ndarray, event: np.ndarray, baseline: SmoothedBaseline
) -> np.ndarray:
    """Log-likelihood ``d * (log h0(t) + eta) - H0(t) * exp(eta)``, for everyone."""
    log_hazard = np.where(event, np.log(baseline.hazard(time)) + risk, 0.0)
    return log_hazard - baseline.cumulative(time) * np.exp(risk)


def date_match(
    baseline: BaselineHazard, time: np.ndarray, event: np.ndarray
) -> np.ndarray:
    """1 when the patient's follow-up time is stored in the model, else 0.

    A death must match a date where the baseline hazard rises; a censored patient may
    match any stored date.
    """
    death_dates = baseline.times[baseline.jumps > 0]
    matches = np.where(event, np.isin(time, death_dates), np.isin(time, baseline.times))
    return matches.astype(float)


def public_knots(reference: Cohort, n_intervals: int = N_INTERVALS) -> np.ndarray:
    """Smoothing grid with equal shares of the reference deaths in each interval.

    It depends on the reference only, so the grid itself reveals nothing about training.
    """
    deaths = reference.time[reference.event]
    inner = np.quantile(deaths, np.arange(1, n_intervals) / n_intervals)
    return np.unique(np.concatenate([[0.0], inner, [reference.time.max()]]))


def compute_signals(
    model: AuditableModel, cohort: Cohort, reference: Cohort
) -> pd.DataFrame:
    """Return the three signals for every patient of ``cohort``.

    ``cohort`` is either ``reference`` itself or made of other patients.
    """
    in_reference = cohort is reference
    if not in_reference and np.isin(cohort.patient_id, reference.patient_id).any():
        raise ValueError("audited patients must not belong to the reference")
    risk = model.predict_risk(cohort.covariates)
    reference_risk = model.predict_risk(reference.covariates)
    exact = model.baseline
    return pd.DataFrame(
        {
            "patient_id": cohort.patient_id,
            "event": cohort.event,
            "partial": partial_likelihood(
                risk,
                cohort.time,
                cohort.event,
                reference_risk,
                reference.time,
                in_reference=in_reference,
            ),
            "likelihood": full_likelihood(
                risk, cohort.time, cohort.event, exact.smooth(public_knots(reference))
            ),
            "date_match": date_match(exact, cohort.time, cohort.event),
        }
    )
