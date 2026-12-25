import numpy as np
import pytest

from survprivacy.data.synthetic import COEFFICIENTS, generate_cohort
from survprivacy.metrics import concordance
from survprivacy.models import BaselineHazard, CoxPH, SurvivalModel


@pytest.mark.parametrize("seed", [4, 23, 58])
def test_cox_recovers_the_known_coefficients(seed):
    cohort = generate_cohort(n=5000, censoring=0.3, seed=seed)
    model = CoxPH(penalizer=0.0).fit(cohort)
    for name, truth in COEFFICIENTS.items():
        # 4 standard errors: a correct fit fails about once in 16,000 coefficients.
        assert abs(model.coefficients[name] - truth) < 4 * model.standard_errors[name]
        assert model.standard_errors[name] < 0.15


def test_cox_implements_the_common_interface():
    assert isinstance(CoxPH(), SurvivalModel)


def test_higher_predicted_risk_means_earlier_death():
    cohort = generate_cohort(n=500, seed=8)
    risk = CoxPH().fit(cohort).predict_risk(cohort.covariates)
    assert risk.shape == (500,)
    assert concordance(cohort, risk) > 0.6


def test_prediction_ignores_column_order():
    cohort = generate_cohort(n=300, seed=8)
    model = CoxPH().fit(cohort)
    shuffled = cohort.covariates[cohort.covariates.columns[::-1]]
    assert np.allclose(
        model.predict_risk(cohort.covariates), model.predict_risk(shuffled)
    )


def test_prediction_rejects_missing_covariates():
    cohort = generate_cohort(n=300, seed=8)
    model = CoxPH().fit(cohort)
    with pytest.raises(ValueError, match="age"):
        model.predict_risk(cohort.covariates.drop(columns="age"))


def test_prediction_before_fit_is_rejected():
    with pytest.raises(RuntimeError, match="fit"):
        CoxPH().predict_risk(generate_cohort(n=50, seed=1).covariates)


def test_penalty_shrinks_the_coefficients():
    cohort = generate_cohort(n=300, seed=8)
    weak = CoxPH(penalizer=0.0).fit(cohort).coefficients
    strong = CoxPH(penalizer=1.0).fit(cohort).coefficients
    assert np.linalg.norm(strong) < np.linalg.norm(weak)


@pytest.mark.parametrize("seed", [4, 23, 58])
def test_concordance_matches_its_definition(seed):
    cohort = generate_cohort(n=80, seed=seed)
    risk = np.random.default_rng(seed).normal(size=80)
    agree = pairs = 0
    for i in np.flatnonzero(cohort.event):
        later = cohort.time > cohort.time[i]
        pairs += later.sum()
        agree += (risk[later] < risk[i]).sum()
    assert concordance(cohort, risk) == pytest.approx(agree / pairs)


@pytest.mark.parametrize("seed", [4, 23, 58])
def test_category_absent_from_training_gets_a_zero_coefficient(seed):
    cohort = generate_cohort(n=300, seed=seed)
    rare = cohort.covariates["subtype_rare"] == 1
    model = CoxPH().fit(cohort.subset(cohort.patient_id[~rare]))
    assert model.coefficients["subtype_rare"] == 0
    assert list(model.coefficients.index) == list(cohort.covariates.columns)

    as_rare = model.predict_risk(cohort.covariates)
    as_reference = model.predict_risk(cohort.covariates.assign(subtype_rare=0.0))
    assert np.array_equal(as_rare, as_reference)


@pytest.mark.parametrize("seed", [4, 23, 58])
def test_baseline_hazard_satisfies_the_breslow_identity(seed):
    # Expected deaths, summed over the training set, equal observed deaths.
    cohort = generate_cohort(n=300, seed=seed, whole_days=True)
    model = CoxPH().fit(cohort)
    expected = model.baseline.cumulative(cohort.time) * np.exp(
        model.predict_risk(cohort.covariates)
    )
    assert expected.sum() == pytest.approx(cohort.event.sum(), rel=1e-6)


def test_cumulative_baseline_is_a_step_function():
    baseline = BaselineHazard(times=[2.0, 5.0, 7.0], jumps=[0.1, 0.0, 0.3])
    at = [0.0, 1.9, 2.0, 6.0, 7.0, 99.0]
    assert baseline.cumulative(at) == pytest.approx([0, 0, 0.1, 0.1, 0.4, 0.4])


def test_smoothed_baseline_keeps_the_value_at_each_knot_and_is_linear_between():
    baseline = BaselineHazard(times=[2.0, 5.0, 7.0], jumps=[0.1, 0.0, 0.3])
    smooth = baseline.smooth(knots=[0.0, 4.0, 8.0])
    assert smooth.cumulative([0, 2, 4, 6, 8]) == pytest.approx([0, 0.05, 0.1, 0.25, 0.4])
    assert smooth.hazard([1, 5]) == pytest.approx([0.025, 0.075])


def test_smoothed_baseline_does_not_depend_on_dates_within_an_interval():
    first = BaselineHazard(times=[2.0, 7.0], jumps=[0.1, 0.3]).smooth([0.0, 4.0, 8.0])
    second = BaselineHazard(times=[3.0, 6.0], jumps=[0.1, 0.3]).smooth([0.0, 4.0, 8.0])
    at = np.linspace(0, 8, 33)
    assert np.allclose(first.cumulative(at), second.cumulative(at))


def test_smoothed_hazard_is_positive_in_an_interval_without_deaths():
    smooth = BaselineHazard(times=[1.0], jumps=[0.2]).smooth([0.0, 2.0, 4.0])
    assert smooth.hazard([3.0])[0] > 0
