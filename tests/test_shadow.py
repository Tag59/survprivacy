import numpy as np
import pytest

from survprivacy.attacks.shadow import train_shadows
from survprivacy.data.synthetic import generate_cohort
from survprivacy.models import CoxPH


def draw(n=100, n_genes=10, seed=5):
    pool = generate_cohort(n + 500, n_genes=n_genes, whole_days=True, seed=seed)
    return pool.subset(pool.patient_id[:n]), pool.subset(pool.patient_id[n:])


def test_member_matrix_says_exactly_who_each_model_was_trained_on():
    cohort, _ = draw()
    seen = []

    def spy(train):
        seen.append(set(train.patient_id))
        return CoxPH().fit(train)

    shadows = train_shadows(cohort, 6, seed=1, fit=spy)
    assert shadows.member.shape == (6, 100)
    for row, ids in zip(shadows.member, seen, strict=True):
        assert set(cohort.patient_id[row]) == ids


def test_every_model_leaves_out_the_requested_share():
    cohort, _ = draw()
    shadows = train_shadows(cohort, 4, seed=1, fit=CoxPH().fit, train_fraction=0.8)
    assert (shadows.member.sum(axis=1) == 80).all()


def test_risk_scores_are_centred_because_a_cox_score_has_no_origin():
    cohort, _ = draw()

    class Shifted:
        def __init__(self, train):
            self._model = CoxPH().fit(train)
            self._shift = train.time.mean()

        def predict_risk(self, covariates):
            return self._model.predict_risk(covariates) + self._shift

    plain = train_shadows(cohort, 3, seed=1, fit=CoxPH().fit)
    shifted = train_shadows(cohort, 3, seed=1, fit=Shifted)
    assert np.allclose(plain.scores["risk"], shifted.scores["risk"])


def test_likelihood_scores_need_a_reference():
    cohort, reference = draw()
    assert set(train_shadows(cohort, 2, seed=1, fit=CoxPH().fit).scores) == {"risk"}
    both = train_shadows(cohort, 2, seed=1, fit=CoxPH().fit, reference=reference)
    assert set(both.scores) == {"risk", "likelihood"}


def test_reference_overlapping_the_cohort_is_rejected():
    cohort, _ = draw()
    with pytest.raises(ValueError, match="reference"):
        train_shadows(cohort, 2, seed=1, fit=CoxPH().fit, reference=cohort)


def test_seed_controls_the_splits():
    cohort, _ = draw()
    a, b, c = (train_shadows(cohort, 3, seed=s, fit=CoxPH().fit) for s in (1, 1, 2))
    assert np.array_equal(a.scores["risk"], b.scores["risk"])
    assert not np.array_equal(a.member, c.member)
