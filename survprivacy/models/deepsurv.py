"""DeepSurv (Katzman et al., 2018): a Cox model whose risk score is a neural network.

Needs PyTorch: pip install "survprivacy[deep]". Runs on CPU or on any device PyTorch
knows. Models of the same shape are trained together, which makes shadow models cheap.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd

from survprivacy.data.cohort import Cohort
from survprivacy.models.base import SurvivalModel
from survprivacy.models.baseline import BaselineHazard
from survprivacy.models.gene_selection import TopVarianceGenes

try:
    import torch
except ImportError as error:
    raise ImportError(
        'DeepSurv needs PyTorch: pip install "survprivacy[deep]"'
    ) from error

Seed = int | np.random.SeedSequence | None


def default_device() -> torch.device:
    """Return the GPU if PyTorch sees one. ROCm devices are also named "cuda"."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cox_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Negative log partial likelihood per death, one value per row (one row per model).

    Ties follow Breslow: everyone followed for at least ``t`` is at risk at ``t``.
    """
    time, order = torch.sort(time, dim=1, descending=True)
    risk, event = risk.gather(1, order), event.gather(1, order)
    at_risk = torch.logcumsumexp(risk, dim=1)
    # Patients sharing a time share the risk set that ends with the last of them.
    last = torch.searchsorted(-time, -time, right=True) - 1
    terms = (risk - at_risk.gather(1, last)) * event
    return -terms.sum(dim=1) / event.sum(dim=1).clamp(min=1)


class DeepSurv:
    """Fully connected network trained on the Cox loss, on the whole training set at once.

    Covariates are standardised on the training set; one that is constant there has no
    effect. Regularised by weight decay only. ``seed`` sets the initial weights, a fresh
    one being drawn if it is None.

    Computations use double precision, so that a CPU and a GPU agree closely.
    """

    def __init__(
        self,
        *,
        hidden: Sequence[int] = (32,),
        epochs: int = 200,
        learning_rate: float = 1e-3,
        weight_decay: float = 10.0,
        seed: Seed = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.hidden = tuple(hidden)
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.seed = seed
        self.device = torch.device(device) if device is not None else default_device()
        self._layers: list[tuple[np.ndarray, np.ndarray]] | None = None
        self._baseline: BaselineHazard | None = None

    def fit(self, cohort: Cohort) -> Self:
        _train_together([self], [cohort])
        return self

    @property
    def baseline(self) -> BaselineHazard:
        """Breslow estimate for a risk score of 0, with one step per date of death."""
        if self._baseline is None:
            raise RuntimeError("call fit() first")
        return self._baseline

    def predict_risk(self, covariates: pd.DataFrame) -> np.ndarray:
        """Return the log partial hazard, centred on the training mean."""
        if self._layers is None:
            raise RuntimeError("call fit() first")
        if missing := sorted(set(self._covariates) - set(covariates.columns)):
            raise ValueError(f"missing covariates: {missing}")
        return self._score(self._standardise(covariates)) - self._centre

    def _learn_scale(self, covariates: pd.DataFrame) -> None:
        self._covariates = list(covariates.columns)
        values = covariates.to_numpy(dtype=float)
        constant = (values == values[0]).all(axis=0)
        self._mean = values.mean(axis=0)
        self._inverse_scale = np.where(
            constant, 0.0, 1 / np.where(constant, 1.0, values.std(axis=0))
        )

    def _standardise(self, covariates: pd.DataFrame) -> np.ndarray:
        values = covariates[self._covariates].to_numpy(dtype=float)
        return (values - self._mean) * self._inverse_scale

    def _initial_layers(self) -> list[tuple[np.ndarray, np.ndarray]]:
        # Drawn by NumPy: the same seed gives the same start on every device.
        rng = np.random.default_rng(self.seed)
        sizes = [len(self._covariates), *self.hidden, 1]
        return [
            (rng.normal(0, np.sqrt(1 / before), (before, after)), np.zeros((1, after)))
            for before, after in zip(sizes, sizes[1:], strict=False)
        ]

    def _score(self, values: np.ndarray) -> np.ndarray:
        *inner, (last, bias) = self._layers
        for weight, offset in inner:
            values = np.maximum(values @ weight + offset, 0)
        return (values @ last + bias)[:, 0]

    def _finish(self, layers: list, values: np.ndarray, cohort: Cohort) -> None:
        self._layers = layers
        risk = self._score(values)
        self._centre = risk.mean()
        hazard = np.exp(risk - self._centre)
        times, deaths = np.unique(cohort.time[cohort.event], return_counts=True)
        order = np.argsort(cohort.time)
        from_here = np.append(np.cumsum(hazard[order][::-1])[::-1], 0.0)
        at_risk = from_here[np.searchsorted(cohort.time[order], times)]
        self._baseline = BaselineHazard(times, deaths / at_risk)


@dataclass(frozen=True)
class DeepSurvRecipe:
    """A way of training DeepSurv models, for audits that need many of them.

    Called on a cohort, it trains one model. ``fit_many`` trains several together, each
    from its own seed. With ``n_genes``, each keeps the most variable genes of its own
    training set.
    """

    n_genes: int | None = None
    hidden: tuple[int, ...] = (32,)
    epochs: int = 200
    learning_rate: float = 1e-3
    weight_decay: float = 10.0
    device: str | None = None

    def __call__(self, cohort: Cohort, seed: Seed = None) -> SurvivalModel:
        return self.fit_many([cohort], [seed])[0]

    def fit_many(
        self, cohorts: Iterable[Cohort], seeds: Iterable[Seed]
    ) -> list[SurvivalModel]:
        """Train one model per cohort. All cohorts must have the same size.

        Cohorts are read one at a time, and only the selected genes are kept in memory.
        """
        models, networks, reduced = [], [], []
        for cohort, seed in zip(cohorts, seeds, strict=True):
            network = model = DeepSurv(
                hidden=self.hidden,
                epochs=self.epochs,
                learning_rate=self.learning_rate,
                weight_decay=self.weight_decay,
                seed=seed,
                device=self.device,
            )
            if self.n_genes is not None:
                model = TopVarianceGenes(network, self.n_genes)
                cohort = model.select(cohort)
            models.append(model)
            networks.append(network)
            reduced.append(cohort)
        _train_together(networks, reduced)
        return models


def _train_together(models: list[DeepSurv], cohorts: list[Cohort]) -> None:
    """Train models that share their settings, each on its own cohort.

    The losses are summed and no weight is shared, so each model learns as if alone.
    """
    if len({cohort.covariates.shape for cohort in cohorts}) != 1:
        raise ValueError("models trained together need training sets of the same size")
    settings, inputs, starts = models[0], [], []
    for model, cohort in zip(models, cohorts, strict=True):
        model._learn_scale(cohort.covariates)
        inputs.append(model._standardise(cohort.covariates))
        starts.append(model._initial_layers())

    def send(arrays: list[np.ndarray]) -> torch.Tensor:
        return torch.from_numpy(np.stack(arrays)).to(settings.device)

    values = send(inputs)
    time = send([cohort.time.astype(float) for cohort in cohorts])
    event = send([cohort.event.astype(float) for cohort in cohorts])
    layers = [
        tuple(send([start[depth][part] for start in starts]) for part in (0, 1))
        for depth in range(len(starts[0]))
    ]
    weights = [weight.requires_grad_() for weight, _ in layers]
    biases = [bias.requires_grad_() for _, bias in layers]
    optimiser = torch.optim.AdamW(
        [
            {"params": weights, "weight_decay": settings.weight_decay},
            {"params": biases, "weight_decay": 0.0},
        ],
        lr=settings.learning_rate,
    )
    for _ in range(settings.epochs):
        optimiser.zero_grad()
        hidden = values
        for weight, bias in layers[:-1]:
            hidden = torch.relu(hidden @ weight + bias)
        risk = (hidden @ layers[-1][0] + layers[-1][1])[..., 0]
        cox_loss(risk, time, event).sum().backward()
        optimiser.step()

    trained = [
        (weight.detach().cpu().numpy(), bias.detach().cpu().numpy())
        for weight, bias in layers
    ]
    for k, (model, cohort) in enumerate(zip(models, cohorts, strict=True)):
        own = [(weight[k].copy(), bias[k].copy()) for weight, bias in trained]
        model._finish(own, inputs[k], cohort)
