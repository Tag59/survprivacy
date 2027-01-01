"""Shadow models: the same recipe trained on many random parts of a cohort.

Each patient is in the training set of some models and out of the others, which shows how
a model behaves towards that very patient in both cases.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from survprivacy.attacks.signals import full_likelihood, public_knots
from survprivacy.data.cohort import Cohort
from survprivacy.data.split import Split, random_split
from survprivacy.models.base import SurvivalModel


@dataclass(frozen=True, eq=False)
class ShadowScores:
    """Scores of every patient under every model, one row per model.

    ``member[k, i]`` is True when model ``k`` was trained on patient ``i``.
    """

    patient_id: np.ndarray
    event: np.ndarray
    member: np.ndarray
    scores: dict[str, np.ndarray]


_GROUP = 64  # models trained together, when the recipe can


def centred_risk(model: SurvivalModel, cohort: Cohort) -> np.ndarray:
    """Risk scores minus their mean over the cohort.

    A Cox score is defined up to a constant, which differs between models.
    """
    risk = model.predict_risk(cohort.covariates)
    return risk - risk.mean()


def train_shadows(
    cohort: Cohort,
    n_models: int,
    *,
    seed: int | np.random.SeedSequence,
    fit: Callable[[Cohort], SurvivalModel],
    train_fraction: float = 0.5,
    reference: Cohort | None = None,
) -> ShadowScores:
    """Train ``n_models`` and score the whole cohort with each.

    The score ``risk`` needs predictions only. With a ``reference`` of non-members and
    models that expose a ``baseline``, the full likelihood is added as ``likelihood``. For
    censored patients it is stored as ``-log(-V)``: same ranking, closer to a Gaussian.

    If ``fit`` has a ``fit_many(cohorts, seeds)`` method, models are trained in groups,
    each from its own seed. An attacker does not know the random start of the audited
    model, so shadows must not all share one.
    """
    knots = None
    if reference is not None:
        if np.isin(cohort.patient_id, reference.patient_id).any():
            raise ValueError("the reference must not contain audited patients")
        knots = public_knots(reference)
    if not isinstance(seed, np.random.SeedSequence):
        seed = np.random.SeedSequence(seed)

    member = np.zeros((n_models, len(cohort)), dtype=bool)
    names = ["risk"] if knots is None else ["risk", "likelihood"]
    scores = {name: np.zeros(member.shape) for name in names}
    split_seeds = seed.spawn(n_models)
    splits = [random_split(cohort, 1 - train_fraction, seed=s) for s in split_seeds]
    for k, model in enumerate(_train_each(cohort, splits, split_seeds, fit)):
        member[k] = np.isin(cohort.patient_id, splits[k].train_ids)
        scores["risk"][k] = centred_risk(model, cohort)
        if knots is not None:
            value = full_likelihood(
                model.predict_risk(cohort.covariates),
                cohort.time,
                cohort.event,
                model.baseline.smooth(knots),
            )
            censored = -np.log(np.maximum(-value, 1e-12))
            scores["likelihood"][k] = np.where(cohort.event, value, censored)
    return ShadowScores(cohort.patient_id, cohort.event, member, scores)


def _train_each(
    cohort: Cohort,
    splits: list[Split],
    split_seeds: list[np.random.SeedSequence],
    fit: Callable[[Cohort], SurvivalModel],
) -> Iterator[SurvivalModel]:
    if not hasattr(fit, "fit_many"):
        for split in splits:
            yield fit(split.apply(cohort)[0])
        return
    for start in range(0, len(splits), _GROUP):
        group = slice(start, start + _GROUP)
        yield from fit.fit_many(
            (split.apply(cohort)[0] for split in splits[group]),
            [seed.spawn(1)[0] for seed in split_seeds[group]],
        )
