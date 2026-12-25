import json

import pytest

from survprivacy.experiments.m1_threshold import (
    Setting,
    draw_figure,
    main,
    run_stability,
    run_threshold,
)
from survprivacy.results import validate_result

SEEDS = [7, 21, 33, 48, 59]
SETTING = Setting(n_genes=60, censoring=0.6)


@pytest.fixture(scope="module")
def result():
    return run_threshold(SETTING, SEEDS, n_train=120, n_reference=1500, jobs=1)


def test_threshold_result_is_publishable(result):
    assert validate_result(result) == []


def test_unresolvable_operating_points_are_declared_not_measured(result):
    # 1,500 non-members, about 600 deceased and 900 censored: neither supports 0.1%.
    assert "tpr_at_0.1pct_likelihood_deceased" in result["not_resolvable"]
    assert "tpr_at_0.1pct_likelihood_deceased" not in result["metrics"]
    assert "tpr_at_1pct_likelihood_deceased" in result["metrics"]


def test_result_reproduces_the_expected_pattern(result):
    metrics = result["metrics"]
    assert metrics["tpr_at_1pct_partial_censored"]["mean"] == 0
    assert metrics["date_match_tpr_deceased"]["mean"] == 1
    assert metrics["date_match_tpr_censored"]["mean"] == 1
    assert metrics["date_match_fpr_deceased"]["mean"] < 0.2


def test_no_auc_is_reported(result):
    assert not any("auc" in name.lower() for name in result["metrics"])


def test_parallel_run_gives_the_same_numbers(result):
    again = run_threshold(SETTING, SEEDS, n_train=120, n_reference=1500, jobs=2)
    assert again["metrics"] == result["metrics"]


def test_stability_result_is_publishable():
    result = run_stability(
        SETTING, SEEDS, n=120, n_reference=1000, n_splits=4, fpr=0.05, jobs=1
    )
    assert validate_result(result) == []
    assert result["metrics"]["mean_flag_rate_in_deceased"]["mean"] > 0


def test_figure_is_written_from_result_files(result, tmp_path):
    source = tmp_path / "a.json"
    source.write_text(json.dumps(result))
    draw_figure([source], tmp_path / "fig.png")
    assert (tmp_path / "fig.png").stat().st_size > 10_000


def test_command_line_refuses_fewer_than_five_seeds(tmp_path):
    with pytest.raises(SystemExit):
        main(["--n-seeds", "4", "--output-dir", str(tmp_path)])
