from dataclasses import replace

import numpy as np
import pytest

from survprivacy.data.split import random_split
from survprivacy.data.synthetic import generate_cohort
from survprivacy.models import CoxPH, SurvivalModel
from survprivacy.models.gene_selection import TopVarianceGenes


def cohort_with_scales():
    cohort = generate_cohort(200, n_genes=10, whole_days=True, seed=3)
    scaled = cohort.covariates.copy()
    scaled["gene_07"] *= 50
    scaled["gene_09"] *= 20
    return replace(cohort, covariates=scaled + 3)


def test_most_variable_genes_are_kept_with_all_clinical_covariates():
    model = TopVarianceGenes(CoxPH(), n_genes=2).fit(cohort_with_scales())
    assert model.genes == ["gene_07", "gene_09"]
    clinical = {"age", "stage", "subtype_B", "subtype_rare"}
    assert set(model.inner.coefficients.index) == clinical | {"gene_07", "gene_09"}


def test_patients_outside_training_change_nothing():
    cohort = cohort_with_scales()
    split = random_split(cohort, 0.5, seed=1)
    train, out = split.apply(cohort)
    altered = replace(out, covariates=out.covariates * 1000)
    model = TopVarianceGenes(CoxPH(), n_genes=3).fit(train)
    before = model.predict_risk(train.covariates)
    model.predict_risk(altered.covariates)
    assert np.array_equal(before, model.predict_risk(train.covariates))
    # One patient alone gets the same score as within a group: no test-time statistics.
    alone = model.predict_risk(out.covariates.iloc[[0]])
    assert alone[0] == pytest.approx(model.predict_risk(out.covariates)[0])


def test_genes_are_standardised_on_the_training_set():
    cohort = cohort_with_scales()
    rescaled = replace(
        cohort,
        covariates=cohort.covariates.assign(gene_07=cohort.covariates["gene_07"] * 9 + 4),
    )
    first = TopVarianceGenes(CoxPH(), n_genes=2).fit(cohort)
    second = TopVarianceGenes(CoxPH(), n_genes=2).fit(rescaled)
    assert np.allclose(
        first.predict_risk(cohort.covariates), second.predict_risk(rescaled.covariates)
    )


def test_wrapped_model_can_be_audited():
    cohort = cohort_with_scales()
    model = TopVarianceGenes(CoxPH(), n_genes=2).fit(cohort)
    assert isinstance(model, SurvivalModel)
    assert set(model.baseline.times) == set(cohort.time)


def test_asking_for_more_genes_than_available_is_rejected():
    with pytest.raises(ValueError, match="10"):
        TopVarianceGenes(CoxPH(), n_genes=11).fit(cohort_with_scales())
