"""Keep the most variable genes, chosen and scaled on the training set only."""

from typing import Self

import numpy as np
import pandas as pd

from survprivacy.data.cohort import Cohort
from survprivacy.models.base import SurvivalModel
from survprivacy.models.baseline import BaselineHazard

GENE_PREFIX = "gene_"


class TopVarianceGenes:
    """Wrap a model so that it sees clinical covariates and ``n_genes`` scaled genes.

    Choosing genes on the whole cohort would let patients outside the training set shape
    the model, and blur the line between members and non-members that an audit relies on.
    """

    def __init__(self, inner: SurvivalModel, n_genes: int) -> None:
        self.inner = inner
        self.n_genes = n_genes
        self.genes: list[str] = []

    def fit(self, cohort: Cohort) -> Self:
        genes = [c for c in cohort.covariates if c.startswith(GENE_PREFIX)]
        if self.n_genes > len(genes):
            raise ValueError(f"{self.n_genes} genes requested, {len(genes)} available")
        values = cohort.covariates[genes].to_numpy()
        spread = values.std(axis=0)
        # Stable sort: equal variances keep the order of the columns.
        top = np.sort(np.argsort(-spread, kind="stable")[: self.n_genes])
        self.genes = [genes[i] for i in top]
        self._mean = values[:, top].mean(axis=0)
        self._scale = np.where(spread[top] > 0, spread[top], 1.0)
        self._clinical = [c for c in cohort.covariates if not c.startswith(GENE_PREFIX)]
        self.inner.fit(
            Cohort(
                covariates=self._transform(cohort.covariates),
                time=cohort.time,
                event=cohort.event,
                patient_id=cohort.patient_id,
                groups=cohort.groups,
                true_risk=cohort.true_risk,
            )
        )
        return self

    @property
    def baseline(self) -> BaselineHazard:
        return self.inner.baseline

    def predict_risk(self, covariates: pd.DataFrame) -> np.ndarray:
        if not self.genes:
            raise RuntimeError("call fit() first")
        return self.inner.predict_risk(self._transform(covariates))

    def _transform(self, covariates: pd.DataFrame) -> pd.DataFrame:
        scaled = (covariates[self.genes].to_numpy() - self._mean) / self._scale
        genes = pd.DataFrame(scaled, columns=self.genes, index=covariates.index)
        return pd.concat([covariates[self._clinical], genes], axis=1)
