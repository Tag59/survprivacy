import numpy as np
import pytest

from survprivacy.attacks.signals import (
    compute_signals,
    date_match,
    partial_likelihood,
    public_knots,
)
from survprivacy.data.synthetic import generate_cohort
from survprivacy.models import BaselineHazard, CoxPH

SEEDS = [4, 23, 58]


@pytest.mark.parametrize("seed", SEEDS)
def test_partial_likelihood_sums_to_the_fitted_log_likelihood(seed):
    cohort = generate_cohort(n=300, seed=seed)
    model = CoxPH(penalizer=0.0).fit(cohort)
    risk = model.predict_risk(cohort.covariates)
    signal = partial_likelihood(
        risk, cohort.time, cohort.event, risk, cohort.time, in_reference=True
    )
    assert signal.sum() == pytest.approx(model.log_likelihood)


def test_partial_likelihood_counts_the_patient_once_in_their_risk_set():
    # At risk at t=2: the patient (score 1) and the reference patient dying at t=3.
    signal = partial_likelihood(
        np.array([1.0]), np.array([2.0]), np.array([True]),
        np.array([5.0, 0.0]), np.array([1.0, 3.0]), in_reference=False,
    )  # fmt: skip
    assert signal[0] == pytest.approx(1 - np.log(np.e + 1))


def test_date_match_uses_death_dates_for_deaths_and_any_date_for_censored():
    baseline = BaselineHazard(times=[2.0, 5.0], jumps=[0.1, 0.0])
    time = np.array([2.0, 5.0, 5.0, 3.0, 3.0])
    event = np.array([True, True, False, True, False])
    assert date_match(baseline, time, event).tolist() == [1, 0, 1, 0, 0]


@pytest.mark.parametrize("seed", SEEDS)
def test_partial_likelihood_is_blind_to_censored_patients_but_likelihood_is_not(seed):
    train, reference = _train_and_reference(seed)
    signals = compute_signals(CoxPH().fit(train), train, reference)
    censored = signals[~signals["event"]]
    assert (censored["partial"] == 0).all()
    assert censored["likelihood"].nunique() > 0.9 * len(censored)


@pytest.mark.parametrize("seed", SEEDS)
def test_every_member_matches_a_stored_date(seed):
    train, reference = _train_and_reference(seed)
    signals = compute_signals(CoxPH().fit(train), train, reference)
    assert (signals["date_match"] == 1).all()


def test_likelihood_signal_does_not_use_exact_dates():
    train, reference = _train_and_reference(4)
    model = CoxPH().fit(train)
    before = compute_signals(model, train, reference)["likelihood"]
    # Knots are at reference dates, so moving training dates within an interval and
    # keeping the jumps must not change the signal.
    exact = model.baseline
    knots = public_knots(reference)
    moved = _nudge_within_intervals(exact, knots)
    after = compute_signals(_WithBaseline(model, moved), train, reference)["likelihood"]
    assert not np.array_equal(exact.times, moved.times)
    assert np.allclose(before, after)


def test_all_signals_are_finite():
    train, reference = _train_and_reference(4)
    model = CoxPH().fit(train)
    for cohort in (train, reference):
        signals = compute_signals(model, cohort, reference)
        assert np.isfinite(signals[["partial", "likelihood", "date_match"]]).all(None)


def _train_and_reference(seed):
    cohort = generate_cohort(n=1200, whole_days=True, seed=seed)
    return cohort.subset(cohort.patient_id[:200]), cohort.subset(cohort.patient_id[200:])


def _nudge_within_intervals(baseline, knots):
    times = baseline.times.copy()
    for i in range(len(times) - 1):
        moved = times[i] + 0.25
        same_side = np.searchsorted(knots, moved) == np.searchsorted(knots, times[i])
        if same_side and moved < times[i + 1]:
            times[i] = moved
    return BaselineHazard(times, baseline.jumps)


class _WithBaseline:
    def __init__(self, model, baseline):
        self.predict_risk, self.baseline = model.predict_risk, baseline
