import pytest

from survprivacy.data.split import Split, random_split
from survprivacy.data.synthetic import generate_cohort


def test_patient_on_both_sides_is_rejected():
    with pytest.raises(ValueError, match="both sides"):
        Split(train_ids=("a", "b"), out_ids=("b", "c"))


def test_duplicate_patient_on_one_side_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        Split(train_ids=("a", "a"), out_ids=("b",))


def test_empty_side_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        Split(train_ids=("a",), out_ids=())


@pytest.mark.parametrize("seed", [2, 19, 77])
def test_random_split_partitions_the_cohort(seed):
    cohort = generate_cohort(n=200, seed=seed)
    split = random_split(cohort, out_fraction=0.3, seed=seed)
    train, out = split.apply(cohort)
    assert set(train.patient_id).isdisjoint(out.patient_id)
    assert set(train.patient_id) | set(out.patient_id) == set(cohort.patient_id)
    assert len(out) == pytest.approx(60, abs=1)


@pytest.mark.parametrize("seed", [2, 19, 77])
def test_random_split_preserves_the_event_rate(seed):
    cohort = generate_cohort(n=200, censoring=0.86, seed=seed)
    train, out = random_split(cohort, out_fraction=0.3, seed=seed).apply(cohort)
    assert train.event.mean() == pytest.approx(out.event.mean(), abs=0.02)


def test_split_depends_on_the_seed():
    cohort = generate_cohort(n=200, seed=1)
    assert random_split(cohort, seed=1) == random_split(cohort, seed=1)
    assert random_split(cohort, seed=1) != random_split(cohort, seed=2)


def test_applying_a_split_to_the_wrong_cohort_is_rejected():
    with pytest.raises(KeyError):
        Split(("a",), ("b",)).apply(generate_cohort(n=50, seed=1))
