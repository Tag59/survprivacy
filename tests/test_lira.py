from functools import lru_cache

import numpy as np
import pytest
from scipy.stats import norm

from survprivacy.attacks.evaluation import tpr_at_fpr
from survprivacy.attacks.lira import (
    audit_model,
    audit_recipe,
    leave_one_out,
    log_likelihood_ratio,
)
from survprivacy.attacks.shadow import train_shadows
from survprivacy.data.split import random_split
from survprivacy.data.synthetic import generate_cohort
from survprivacy.models import CoxPH

SEEDS = [6, 31, 90]


def test_ratio_matches_two_fitted_gaussians():
    rng = np.random.default_rng(3)
    scores, member = rng.normal(size=(40, 1)), np.arange(40)[:, None] % 2 == 0
    inside, outside = scores[member], scores[~member]
    expected = norm.logpdf(0.7, inside.mean(), inside.std(ddof=1)) - norm.logpdf(
        0.7, outside.mean(), outside.std(ddof=1)
    )
    ratio = log_likelihood_ratio(np.array([0.7]), scores, member)
    assert ratio == pytest.approx([expected])


def test_ratio_works_whichever_way_membership_moves_the_score():
    rng = np.random.default_rng(3)
    member = np.arange(200)[:, None] % 2 == 0
    noise = rng.normal(size=(200, 2))
    scores = noise + np.where(member, [[5.0, -5.0]], 0.0)
    ratio = log_likelihood_ratio(np.array([5.0, -5.0]), scores, np.tile(member, 2))
    assert (ratio > 5).all()


def test_no_evidence_when_a_side_has_fewer_than_two_shadows():
    scores = np.random.default_rng(3).normal(size=(10, 1))
    member = np.zeros((10, 1), dtype=bool)
    member[0] = True
    assert log_likelihood_ratio(np.array([1.0]), scores, member) == [0.0]


def test_constant_score_carries_no_evidence():
    member = np.arange(10)[:, None] % 2 == 0
    assert log_likelihood_ratio(np.zeros(1), np.zeros((10, 1)), member) == [0.0]


def test_target_model_is_never_its_own_shadow():
    # Only the target's own row reveals membership: using it would show at once.
    rng = np.random.default_rng(3)
    member = rng.random((30, 50)) < 0.5
    scores = rng.normal(size=(30, 50))
    before = leave_one_out(scores, member, n_shadows=29, seed=1)
    flipped = member.copy()
    flipped[4] = ~flipped[4]
    after = leave_one_out(scores, flipped, n_shadows=29, seed=1)
    assert np.array_equal(before[4], after[4])
    assert not np.array_equal(before[5], after[5])


def test_more_shadows_than_available_is_rejected():
    with pytest.raises(ValueError, match="shadows"):
        leave_one_out(np.zeros((10, 3)), np.zeros((10, 3), bool), n_shadows=10, seed=1)


@pytest.fixture(scope="module", params=SEEDS)
def shadows(request):
    cohort = generate_cohort(120, n_genes=40, whole_days=True, seed=request.param)
    return train_shadows(cohort, 48, seed=request.param, fit=CoxPH().fit)


def rates(shadows, member, fpr=0.05):
    ratio = leave_one_out(shadows.scores["risk"], member, n_shadows=47, seed=1)
    dead = shadows.event
    return tpr_at_fpr(
        ratio[:, dead][member[:, dead]], ratio[:, dead][~member[:, dead]], fpr
    )


def test_positive_control_overfitted_models_are_attacked(shadows):
    assert rates(shadows, shadows.member).tpr > 0.12


def test_negative_control_unrelated_labels_give_chance_level(shadows):
    # Same models, but labels drawn without looking at who was trained on.
    fake = np.random.default_rng(8).random(shadows.member.shape) < 0.5
    assert rates(shadows, fake).tpr == pytest.approx(0.05, abs=0.03)


@lru_cache
def audited(seed, n=240, train_size=120):
    cohort = generate_cohort(n, n_genes=40, whole_days=True, seed=seed)
    split = random_split(cohort, 1 - train_size / n, seed=seed)
    model = CoxPH().fit(split.apply(cohort)[0])
    audit = audit_model(model, cohort, split, fit=CoxPH().fit, n_shadows=40, seed=seed)
    return cohort, split, audit


def test_audit_of_one_model_exposes_members_and_not_the_others():
    audits = [audited(seed)[2] for seed in SEEDS]
    flagged = {
        member: np.mean([(a["exposure"][a["member"] == member] <= 0.05) for a in audits])
        for member in (True, False)
    }
    assert flagged[False] == pytest.approx(0.05, abs=0.03)
    assert flagged[True] > 2 * flagged[False]


def test_audit_lists_every_patient_with_their_membership():
    cohort, split, audit = audited(6)
    assert list(audit["patient_id"]) == list(cohort.patient_id)
    assert set(audit.loc[audit["member"], "patient_id"]) == set(split.train_ids)
    assert audit["exposure"].between(0, 1, inclusive="right").all()


def test_shadows_have_the_training_size_of_the_audited_model():
    # Shadows of another size overfit differently, which breaks the comparison.
    cohort = generate_cohort(200, whole_days=True, seed=6)
    split = random_split(cohort, 0.25, seed=6)
    sizes = []

    def spy(train):
        sizes.append(len(train))
        return CoxPH().fit(train)

    model = CoxPH().fit(split.apply(cohort)[0])
    audit_model(model, cohort, split, fit=spy, n_shadows=20, seed=1)
    assert sizes == [150] * 20


def test_audit_needs_enough_patients_the_model_never_saw():
    cohort = generate_cohort(200, whole_days=True, seed=6)
    split = random_split(cohort, 0.05, seed=6)
    model = CoxPH().fit(split.apply(cohort)[0])
    with pytest.raises(ValueError, match="audit_recipe"):
        audit_model(model, cohort, split, fit=CoxPH().fit, n_shadows=40, seed=1)


def test_recipe_audit_reports_how_often_membership_gives_each_patient_away():
    cohort = generate_cohort(120, n_genes=40, whole_days=True, seed=6)
    audit = audit_recipe(cohort, fit=CoxPH().fit, n_models=48, seed=1, fpr=0.05)
    dead = audit[audit["event"]]
    assert dead["flag_rate_in"].mean() > 2 * dead["flag_rate_out"].mean()
    assert dead["flag_rate_out"].mean() <= 0.06
