import pytest

from survprivacy.results import build_result, render_table, validate_result

SEEDS = [11, 12, 13, 14, 15]
VALUES = [0.60, 0.62, 0.64, 0.66, 0.68]


def make_result():
    return build_result("demo", SEEDS, {"c_index_test": VALUES}, config={"n": 10})


def test_build_result_reports_mean_and_sample_std():
    metric = make_result()["metrics"]["c_index_test"]
    assert metric["per_seed"] == VALUES
    assert metric["mean"] == pytest.approx(0.64)
    assert metric["std"] == pytest.approx(0.0316227766)


def test_valid_result_has_no_problem():
    assert validate_result(make_result()) == []


def test_fewer_than_five_seeds_is_rejected():
    with pytest.raises(ValueError, match="at least 5 distinct seeds"):
        build_result("demo", SEEDS[:4], {"m": VALUES[:4]}, config={})


def test_repeated_seeds_do_not_count_as_distinct():
    with pytest.raises(ValueError, match="at least 5 distinct seeds"):
        build_result("demo", [42] * 5, {"m": VALUES}, config={})


@pytest.mark.parametrize("field", ["mean", "std"])
def test_tampered_summary_is_detected(field):
    result = make_result()
    result["metrics"]["c_index_test"][field] += 0.01
    assert any(field in problem for problem in validate_result(result))


def test_missing_per_seed_value_is_detected():
    result = make_result()
    result["metrics"]["c_index_test"]["per_seed"].pop()
    assert any("5 seeds" in problem for problem in validate_result(result))


def test_non_finite_value_is_detected():
    result = make_result()
    result["metrics"]["c_index_test"]["per_seed"][0] = float("nan")
    assert any("finite" in problem for problem in validate_result(result))


@pytest.mark.parametrize("broken", [{}, [], {"seeds": SEEDS, "metrics": {}}])
def test_malformed_result_is_detected(broken):
    assert validate_result(broken)


def test_table_shows_mean_std_and_seed_count():
    table = render_table(make_result())
    assert "0.640 ± 0.032" in table
    assert "| 5 |" in table


def test_table_can_be_restricted_to_some_metrics():
    result = build_result("demo", SEEDS, {"a_x": VALUES, "b_x": VALUES}, config={})
    table = render_table(result, "a_*")
    assert "a_x" in table
    assert "b_x" not in table


def test_table_shows_what_could_not_be_resolved_and_the_sample_sizes():
    result = build_result(
        "demo", SEEDS, {"a": VALUES}, config={},
        not_resolvable=["tpr_at_0.1pct_deceased"],
        counts={"nonmembers_deceased": [840, 850, 860, 870, 880]},
    )  # fmt: skip
    table = render_table(result)
    assert "| `tpr_at_0.1pct_deceased` | not resolvable | 5 |" in table
    assert "nonmembers_deceased 840–880" in table


@pytest.mark.parametrize("field", ["counts", "curves"])
def test_per_seed_details_must_cover_every_seed(field):
    result = make_result() | {field: {"x": [1, 2]}}
    assert any(field in problem for problem in validate_result(result))


@pytest.mark.parametrize(("size", "valid"), [(9, False), (10, True)])
def test_real_cohort_results_need_ten_patients_per_group(size, valid):
    counts = {"patients_deceased": [50, 50, 50, 50, size]}
    result = make_result() | {"real_patients": True, "counts": counts}
    assert (validate_result(result) == []) is valid


def test_real_cohort_results_must_state_group_sizes():
    assert validate_result(make_result() | {"real_patients": True})


def test_small_groups_are_fine_on_synthetic_data():
    counts = {"patients_deceased": [3] * 5}
    assert validate_result(make_result() | {"counts": counts}) == []
