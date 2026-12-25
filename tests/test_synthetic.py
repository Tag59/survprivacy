import numpy as np
import pytest

from survprivacy.data.synthetic import COEFFICIENTS, RARE_SUBTYPE, generate_cohort

SEEDS = [3, 17, 101]


def test_same_seed_gives_same_cohort():
    first, second = generate_cohort(seed=5), generate_cohort(seed=5)
    assert first.covariates.equals(second.covariates)
    assert np.array_equal(first.time, second.time)


def test_different_seeds_give_different_cohorts():
    first, second = generate_cohort(seed=5), generate_cohort(seed=6)
    assert not np.array_equal(first.time, second.time)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("target", [0.3, 0.86])
def test_censoring_matches_the_requested_fraction(seed, target):
    cohort = generate_cohort(n=500, censoring=target, seed=seed)
    assert (~cohort.event).mean() == pytest.approx(target, abs=0.01)


@pytest.mark.parametrize("seed", SEEDS)
def test_true_risk_is_the_linear_predictor(seed):
    cohort = generate_cohort(seed=seed)
    expected = cohort.covariates[list(COEFFICIENTS)] @ np.array(
        list(COEFFICIENTS.values())
    )
    assert np.allclose(cohort.true_risk, expected)


@pytest.mark.parametrize("seed", SEEDS)
def test_rare_subgroup_is_present_and_small(seed):
    cohort = generate_cohort(n=400, seed=seed)
    share = (cohort.groups["subtype"] == RARE_SUBTYPE).mean()
    assert 0 < share < 0.12


@pytest.mark.parametrize("seed", SEEDS)
def test_genes_are_correlated(seed):
    genes = generate_cohort(n=2000, seed=seed).covariates.filter(like="gene_")
    corr = genes.corr().to_numpy()
    assert corr[np.triu_indices_from(corr, 1)].mean() > 0.2


def test_impossible_censoring_is_rejected():
    with pytest.raises(ValueError, match="censoring"):
        generate_cohort(censoring=1.0, seed=1)


@pytest.mark.parametrize("seed", SEEDS)
def test_whole_days_only_changes_the_time_unit(seed):
    months = generate_cohort(seed=seed)
    days = generate_cohort(seed=seed, whole_days=True)
    assert np.array_equal(days.time, np.ceil(months.time * 30.4375))
    assert np.array_equal(days.event, months.event)
    assert days.covariates.equals(months.covariates)
