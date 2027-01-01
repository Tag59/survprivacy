from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from survprivacy.attacks.lira import audit_model  # noqa: E402
from survprivacy.attacks.shadow import train_shadows  # noqa: E402
from survprivacy.data.split import random_split  # noqa: E402
from survprivacy.data.synthetic import generate_cohort  # noqa: E402
from survprivacy.metrics import concordance  # noqa: E402
from survprivacy.models import CoxPH, SurvivalModel  # noqa: E402
from survprivacy.models.deepsurv import (  # noqa: E402
    DeepSurv,
    DeepSurvRecipe,
    cox_loss,
    default_device,
)

CPU = {"device": "cpu"}


def cohort_of(n=200, genes=5, **options):
    return generate_cohort(
        n, n_genes=genes, **({"whole_days": True, "seed": 4} | options)
    )


def test_loss_matches_a_direct_computation_with_tied_times():
    rng = np.random.default_rng(1)
    time = rng.integers(1, 12, size=(2, 40)).astype(float)
    event = rng.random((2, 40)) < 0.5
    risk = rng.normal(size=(2, 40))
    expected = [
        -np.mean([r[i] - np.log(np.exp(r[t >= t[i]]).sum()) for i in range(40) if e[i]])
        for r, t, e in zip(risk, time, event, strict=True)
    ]
    loss = cox_loss(torch.tensor(risk), torch.tensor(time), torch.tensor(event))
    assert loss.numpy() == pytest.approx(np.array(expected))


def test_without_hidden_layer_it_finds_the_cox_solution():
    cohort = cohort_of(400, 3, whole_days=False)
    linear = DeepSurv(
        hidden=(), weight_decay=0, epochs=3000, learning_rate=0.01, seed=0, **CPU
    ).fit(cohort)
    cox = CoxPH(penalizer=0).fit(cohort)
    ours = linear.predict_risk(cohort.covariates)
    theirs = cox.predict_risk(cohort.covariates)
    assert ours - ours.mean() == pytest.approx(theirs - theirs.mean(), abs=0.01)


def test_ranks_unseen_patients_about_as_well_as_cox():
    pool = cohort_of(1500, 10, censoring=0.6)
    train, test = random_split(pool, 0.5, seed=1).apply(pool)

    def score(model):
        return concordance(test, model.fit(train).predict_risk(test.covariates))

    assert score(DeepSurv(seed=0, **CPU)) > score(CoxPH()) - 0.04


def test_same_seed_same_model_and_other_seed_other_model():
    cohort = cohort_of()
    first, second, other = (
        DeepSurv(seed=s, epochs=20, **CPU).fit(cohort).predict_risk(cohort.covariates)
        for s in (1, 1, 2)
    )
    assert np.array_equal(first, second)
    assert not np.allclose(first, other)


def test_training_together_or_alone_gives_the_same_models():
    cohorts = [cohort_of(seed=s) for s in range(3)]
    seeds = np.random.SeedSequence(5).spawn(3)
    recipe = DeepSurvRecipe(epochs=50, **CPU)
    together = recipe.fit_many(cohorts, seeds)
    for model, cohort, seed in zip(together, cohorts, seeds, strict=True):
        alone = recipe.fit_many([cohort], [seed])[0]
        assert model.predict_risk(cohort.covariates) == pytest.approx(
            alone.predict_risk(cohort.covariates), abs=1e-6
        )


def test_training_sets_of_different_sizes_are_rejected():
    with pytest.raises(ValueError, match="same size"):
        DeepSurvRecipe(**CPU).fit_many([cohort_of(100), cohort_of(120)], [1, 2])


def test_covariate_constant_in_training_has_no_effect():
    cohort = cohort_of()
    covariates = cohort.covariates.assign(subtype_rare=0.0)
    model = DeepSurv(seed=0, epochs=20, **CPU).fit(replace(cohort, covariates=covariates))
    changed = covariates.assign(subtype_rare=1.0)
    assert np.array_equal(model.predict_risk(covariates), model.predict_risk(changed))


def test_it_offers_what_an_audit_needs():
    cohort = cohort_of()
    model = DeepSurv(seed=0, **CPU).fit(cohort)
    assert isinstance(model, SurvivalModel)
    # Breslow baseline: expected deaths over the training set equal observed deaths.
    hazard = model.baseline.cumulative(cohort.time)
    expected = (hazard * np.exp(model.predict_risk(cohort.covariates))).sum()
    assert expected == pytest.approx(cohort.event.sum())


def test_use_before_fit_and_missing_covariates_are_reported():
    cohort = cohort_of()
    with pytest.raises(RuntimeError, match="fit"):
        DeepSurv(**CPU).predict_risk(cohort.covariates)
    model = DeepSurv(seed=0, epochs=2, **CPU).fit(cohort)
    with pytest.raises(ValueError, match="age"):
        model.predict_risk(cohort.covariates.drop(columns="age"))


def test_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert default_device() == torch.device("cpu")


def test_no_code_assumes_cuda():
    package = Path(__file__).parents[1] / "survprivacy"
    assert not [p for p in package.rglob("*.py") if ".cuda()" in p.read_text()]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_agrees_with_cpu():
    cohort = cohort_of(400, 100)
    cpu = DeepSurv(seed=0, device="cpu").fit(cohort).predict_risk(cohort.covariates)
    gpu = DeepSurv(seed=0, device="cuda").fit(cohort).predict_risk(cohort.covariates)
    assert gpu == pytest.approx(cpu, abs=1e-3)


def test_shadows_use_the_same_splits_and_a_new_start_for_each_model():
    cohort = cohort_of(60)
    recipe = DeepSurvRecipe(epochs=5, **CPU)
    shadows = train_shadows(cohort, 4, seed=3, fit=recipe)
    cox = train_shadows(cohort, 4, seed=3, fit=lambda train: CoxPH().fit(train))
    assert np.array_equal(shadows.member, cox.member)
    again = train_shadows(cohort, 4, seed=3, fit=recipe)
    assert np.array_equal(shadows.scores["risk"], again.scores["risk"])

    starts = DeepSurvRecipe(epochs=0, **CPU)
    untrained = train_shadows(cohort, 2, seed=3, fit=starts).scores["risk"]
    assert abs(np.corrcoef(untrained)[0, 1]) < 0.95


def test_genes_are_selected_on_each_training_set():
    cohort = cohort_of(100, 20)
    train, _ = random_split(cohort, 0.5, seed=1).apply(cohort)
    model = DeepSurvRecipe(n_genes=4, epochs=5, **CPU).fit_many([train], [0])[0]
    spread = train.covariates.filter(like="gene_").to_numpy().std(axis=0)
    top = train.covariates.filter(like="gene_").columns[np.sort(np.argsort(-spread)[:4])]
    assert model.genes == list(top)


def test_overfitted_model_can_be_audited():
    cohort = cohort_of(200, 60, censoring=0.6)
    split = random_split(cohort, 0.5, seed=2)
    recipe = DeepSurvRecipe(**CPU)
    model = recipe(split.apply(cohort)[0])
    audit = audit_model(model, cohort, split, fit=recipe, seed=1, n_shadows=48)
    died = audit[audit["event"]]
    assert died[died["member"]]["exposure"].median() < 0.3
    assert 0.35 < audit[~audit["member"]]["exposure"].mean() < 0.65
