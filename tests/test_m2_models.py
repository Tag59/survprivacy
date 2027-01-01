import json
from dataclasses import replace

import numpy as np
import pytest

from survprivacy.attacks.lira import flag_rates, leave_one_out
from survprivacy.attacks.shadow import train_shadows
from survprivacy.data.synthetic import generate_cohort
from survprivacy.experiments.m2_lira import measure
from survprivacy.experiments.m2_tcga import CoxRecipe, draw_figure, run_tcga
from survprivacy.metrics import concordance
from survprivacy.models import CoxPH
from survprivacy.results import validate_result

SEEDS = [7, 21, 33, 48, 59]
SMALL = {"n_models": 20, "shadow_counts": (8, 19)}


def invented_cohort():
    return generate_cohort(120, n_genes=40, censoring=0.6, whole_days=True, seed=1)


@pytest.fixture(scope="module")
def result():
    return run_tcga(
        "cox_g20", CoxRecipe(20, 0.1), SEEDS, load=invented_cohort, jobs=2, **SMALL
    )


def test_real_patient_rules_apply(result):
    assert result["real_patients"] is True
    assert validate_result(result) == []


def test_utility_is_reported_next_to_the_risk(result):
    metrics = result["metrics"]
    assert metrics["c_index_train"]["mean"] > metrics["c_index_held_out"]["mean"]
    assert "tpr_at_1pct_lira_risk_k19_deceased" in metrics


def test_cohort_is_fixed_and_this_is_stated(result):
    assert len(set(result["counts"]["patients_deceased"])) == 1
    assert "one real cohort" in result["config"]["variance_over"]


def test_held_out_c_index_uses_only_patients_each_model_never_saw():
    cohort = invented_cohort()
    shadows = train_shadows(cohort, 6, seed=1, fit=lambda train: CoxPH().fit(train))
    expected = np.mean(
        [
            concordance(
                cohort.subset(cohort.patient_id[~inside]),
                shadows.scores["risk"][k][~inside],
            )
            for k, inside in enumerate(shadows.member)
        ]
    )
    values = measure(shadows, (5,), 0, time=cohort.time).values
    assert values["c_index_held_out"] == pytest.approx(expected)


def test_share_standing_for_a_few_real_patients_is_withheld():
    cohort = invented_cohort()
    shadows = train_shadows(cohort, 20, seed=1, fit=lambda train: CoxPH().fit(train))
    name = "share_flagged_half_the_time_in_deceased"
    shown = measure(shadows, (19,), 0).values[name]
    count = shown * cohort.event.sum()
    assert count > 0
    few = measure(shadows, (19,), 0, min_group=round(count) + 1).values[name]
    enough = measure(shadows, (19,), 0, min_group=round(count)).values[name]
    assert few is None
    assert enough == shown
    # Nobody flagged reveals nobody.
    nobody = replace(shadows, scores={"risk": np.zeros_like(shadows.scores["risk"])})
    assert measure(nobody, (19,), 0, min_group=10).values[name] == 0


def test_figure_is_written(result, tmp_path):
    source = tmp_path / "a.json"
    source.write_text(json.dumps(result))
    draw_figure([source], tmp_path / "fig.png")
    assert (tmp_path / "fig.png").stat().st_size > 10_000


def test_deepsurv_is_attacked_on_the_cohorts_used_for_cox():
    pytest.importorskip("torch")
    from survprivacy.experiments.common import Setting
    from survprivacy.experiments.m2_deepsurv import run_deepsurv
    from survprivacy.experiments.m2_lira import run_lira

    setting, sizes = Setting(20, 0.6), {"n": 80, "n_reference": 400} | SMALL
    deep = run_deepsurv(setting, SEEDS, jobs=2, **sizes)
    cox = run_lira(setting, SEEDS, jobs=2, **sizes)
    assert validate_result(deep) == []
    for count in ("patients_deceased", "nonmember_pairs_deceased"):
        assert deep["counts"][count] == cox["counts"][count]
    assert "c_index_held_out" in deep["metrics"]
    assert "torch" in deep["environment"]


def test_uncertainty_between_patients_is_reported():
    """Seeds reuse the same patients, so their spread alone looks far too small."""
    cohort = invented_cohort()
    shadows = train_shadows(cohort, 20, seed=1, fit=lambda train: CoxPH().fit(train))
    values = measure(shadows, (19,), 0, time=cohort.time).values
    ratios = leave_one_out(shadows.scores["risk"], shadows.member, n_shadows=19, seed=0)
    rates, _ = flag_rates(ratios, shadows.member, cohort.event, 0.01)
    died = rates[cohort.event]
    expected = died.std(ddof=1) / np.sqrt(len(died))
    name = "patient_standard_error_at_1pct_lira_risk_k19_deceased"
    assert values[name] == pytest.approx(expected)
