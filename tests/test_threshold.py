import numpy as np
import pytest

from survprivacy.attacks.evaluation import tpr_at_fpr
from survprivacy.attacks.signals import compute_signals
from survprivacy.attacks.threshold import score_patients
from survprivacy.data.synthetic import generate_cohort
from survprivacy.models import CoxPH

SEEDS = [6, 31, 90]


def draw(seed, n_genes, n_other=4000, censoring=0.6):
    cohort = generate_cohort(
        200 + 2 * n_other,
        n_genes=n_genes,
        censoring=censoring,
        whole_days=True,
        seed=seed,
    )
    ids = cohort.patient_id
    return (
        cohort.subset(ids[:200]),
        cohort.subset(ids[200 : 200 + n_other]),
        cohort.subset(ids[200 + n_other :]),
    )


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("signal", ["partial", "likelihood", "date_match"])
def test_negative_control_patients_the_model_never_saw_are_not_flagged(seed, signal):
    train, unseen, reference = draw(seed, n_genes=100)
    model = CoxPH().fit(train)
    scored = compute_signals(model, unseen, reference)
    base = compute_signals(model, reference, reference)
    for status in (True, False):
        a = scored.loc[scored["event"] == status, signal].to_numpy()
        b = base.loc[base["event"] == status, signal].to_numpy()
        if signal == "date_match":
            rate, expected = a.mean(), b.mean()
        else:
            point = tpr_at_fpr(a, b, 0.05)
            rate, expected = point.tpr, point.fpr
        spread = np.sqrt(expected * (1 - expected) * (1 / len(a) + 1 / len(b)))
        assert abs(rate - expected) <= 4 * spread


@pytest.mark.parametrize("seed", SEEDS)
def test_positive_control_overfitted_model_exposes_deceased_members(seed):
    train, _, reference = draw(seed, n_genes=100, censoring=0.8)
    model = CoxPH().fit(train)
    members = compute_signals(model, train, reference).query("event")["likelihood"]
    others = compute_signals(model, reference, reference).query("event")["likelihood"]
    assert tpr_at_fpr(members, others, 0.05).tpr > 0.15


def test_exposure_is_the_share_of_similar_nonmembers_scoring_as_high():
    train, _, reference = draw(6, n_genes=10, n_other=500)
    model = CoxPH().fit(train)
    scores = score_patients(model, train, reference)
    others = compute_signals(model, reference, reference)
    row = scores.iloc[0]
    same = others.loc[others["event"] == row["event"], "likelihood"]
    expected = (1 + (same >= row["likelihood"]).sum()) / (1 + len(same))
    assert row["exposure"] == pytest.approx(expected)
    assert scores["exposure"].between(0, 1, inclusive="right").all()
    assert list(scores["patient_id"]) == list(train.patient_id)


def test_reference_containing_an_audited_patient_is_rejected():
    train, _, reference = draw(6, n_genes=10, n_other=500)
    model = CoxPH().fit(train)
    with pytest.raises(ValueError, match="reference"):
        score_patients(model, reference.subset(reference.patient_id[:5]), reference)
