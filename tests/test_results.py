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
