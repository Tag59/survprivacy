import numpy as np
import pytest

from survprivacy.attacks.stability import repeated_audit
from survprivacy.data.synthetic import generate_cohort
from survprivacy.models import CoxPH


def draw(n_genes=10, n_reference=1000, seed=5):
    pool = generate_cohort(120 + n_reference, n_genes=n_genes, whole_days=True, seed=seed)
    return pool.subset(pool.patient_id[:120]), pool.subset(pool.patient_id[120:])


def run(cohort, reference, **changes):
    options = {"n_splits": 6, "fpr": 0.05, "seed": 1, "fit": CoxPH().fit} | changes
    return repeated_audit(cohort, reference, **options)


def test_each_patient_is_audited_once_per_split():
    cohort, reference = draw()
    audit = run(cohort, reference)
    assert list(audit["patient_id"]) == list(cohort.patient_id)
    assert (audit["n_in"] + audit["n_out"] == 6).all()
    assert audit["n_in"].mean() == pytest.approx(3, abs=0.1)


def test_audited_models_are_trained_only_on_patients_counted_as_in():
    cohort, reference = draw()
    seen = []

    def spy(train):
        seen.append(set(train.patient_id))
        return CoxPH().fit(train)

    audit = run(cohort, reference, fit=spy)
    for _, row in audit.iterrows():
        assert row["n_in"] == sum(row["patient_id"] in ids for ids in seen)
    assert all(ids.isdisjoint(reference.patient_id) for ids in seen)


def test_overfitted_models_flag_deceased_patients_more_often_when_members():
    cohort, reference = draw(n_genes=40)
    deceased = run(cohort, reference, n_splits=12).query("event")
    assert deceased["rate_in"].mean() > 2 * deceased["rate_out"].mean()


def test_rate_is_missing_when_a_patient_was_never_on_that_side():
    cohort, reference = draw()
    audit = run(cohort, reference, n_splits=1)
    assert np.isnan(audit.loc[audit["n_in"] == 0, "rate_in"]).all()
    assert audit.loc[audit["n_in"] == 1, "rate_in"].isin([0, 1]).all()


def test_too_small_a_reference_is_rejected():
    cohort, reference = draw(n_reference=100)
    with pytest.raises(ValueError, match="non-members"):
        run(cohort, reference, fpr=0.01)
