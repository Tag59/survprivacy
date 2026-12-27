import json

import pytest

from survprivacy.experiments.common import Setting
from survprivacy.experiments.m2_lira import draw_figure, run_lira
from survprivacy.results import validate_result

SEEDS = [7, 21, 33, 48, 59]


@pytest.fixture(scope="module")
def result():
    return run_lira(
        Setting(n_genes=40, censoring=0.6), SEEDS,
        n=100, n_reference=500, n_models=20, shadow_counts=(8, 19), jobs=2,
    )  # fmt: skip


def test_result_is_publishable(result):
    assert validate_result(result) == []


def test_every_attack_is_reported_for_both_statuses(result):
    for status in ("deceased", "censored"):
        for attack in (
            "threshold_likelihood", "threshold_risk", "lira_likelihood_k19",
            "lira_risk_k8", "lira_risk_k19",
        ):  # fmt: skip
            assert f"tpr_at_1pct_{attack}_{status}" in result["metrics"]


def test_gain_is_paired_by_seed(result):
    metrics = result["metrics"]
    gain = metrics["gain_at_1pct_lira_risk_over_threshold_deceased"]["per_seed"]
    lira = metrics["tpr_at_1pct_lira_risk_k19_deceased"]["per_seed"]
    base = metrics["tpr_at_1pct_threshold_likelihood_deceased"]["per_seed"]
    assert gain == pytest.approx([a - b for a, b in zip(lira, base, strict=True)])


def test_pairs_are_not_presented_as_patients(result):
    assert "nonmember_pairs_deceased" in result["counts"]
    assert "patients_deceased" in result["counts"]


def test_figure_is_written(result, tmp_path):
    source = tmp_path / "a.json"
    source.write_text(json.dumps(result))
    draw_figure([source], tmp_path / "fig.png")
    assert (tmp_path / "fig.png").stat().st_size > 10_000
