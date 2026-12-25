import numpy as np
import pandas as pd
import pytest

from survprivacy.data.cohort import Cohort


def make_cohort(**changes):
    fields = {
        "covariates": pd.DataFrame({"x": [0.1, 0.2, 0.3]}),
        "time": np.array([1.0, 2.0, 3.0]),
        "event": np.array([True, False, True]),
        "patient_id": np.array(["a", "b", "c"]),
        "groups": pd.DataFrame({"stage": ["I", "II", "I"]}),
    }
    return Cohort(**(fields | changes))


def test_subset_keeps_every_field_aligned_in_requested_order():
    sub = make_cohort(true_risk=np.array([1.0, 2.0, 3.0])).subset(["c", "a"])
    assert list(sub.patient_id) == ["c", "a"]
    assert list(sub.time) == [3.0, 1.0]
    assert list(sub.event) == [True, True]
    assert list(sub.covariates["x"]) == [0.3, 0.1]
    assert list(sub.groups["stage"]) == ["I", "I"]
    assert list(sub.true_risk) == [3.0, 1.0]


def test_subset_rejects_unknown_patient():
    with pytest.raises(KeyError, match="zzz"):
        make_cohort().subset(["a", "zzz"])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"time": np.array([1.0, 2.0])}, "length"),
        ({"patient_id": np.array(["a", "a", "c"])}, "unique"),
        ({"time": np.array([1.0, -2.0, 3.0])}, "time"),
        ({"time": np.array([1.0, np.nan, 3.0])}, "time"),
        ({"covariates": pd.DataFrame({"x": [0.1, np.nan, 0.3]})}, "covariates"),
        ({"event": np.array([0, 1, 2])}, "event"),
    ],
)
def test_invalid_cohort_is_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        make_cohort(**changes)
