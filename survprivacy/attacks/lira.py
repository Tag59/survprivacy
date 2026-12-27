"""LiRA: a membership test calibrated for each patient (Carlini et al., 2022).

For one patient, shadow models trained with and without them give two distributions of the
score. The attack asks which one explains the audited model better. Unlike a threshold
shared by all patients, it is not fooled by people who are simply unusual.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from survprivacy.attacks.evaluation import threshold_at_fpr
from survprivacy.attacks.shadow import centred_risk, train_shadows
from survprivacy.data.cohort import Cohort
from survprivacy.data.split import Split
from survprivacy.models.base import SurvivalModel

_MIN_VARIANCE = 1e-12
_MIN_SHADOWS_PER_SIDE = 4


def log_likelihood_ratio(
    target: np.ndarray, scores: np.ndarray, member: np.ndarray
) -> np.ndarray:
    """Return, per patient, the log ratio "trained on" over "not trained on".

    ``target`` holds the scores given by the audited model; ``scores`` and ``member`` have
    one row per shadow model. Each side is modelled by a Gaussian. A patient with fewer
    than two shadow models on either side gets 0: no evidence.
    """
    log_density = []
    enough = np.ones(len(target), dtype=bool)
    for side in (member, ~member):
        n = side.sum(axis=0)
        enough &= n >= 2
        mean = np.where(side, scores, 0).sum(axis=0) / np.maximum(n, 1)
        squares = np.where(side, (scores - mean) ** 2, 0).sum(axis=0)
        variance = np.maximum(squares / np.maximum(n - 1, 1), _MIN_VARIANCE)
        log_density.append(-0.5 * (np.log(variance) + (target - mean) ** 2 / variance))
    return np.where(enough, log_density[0] - log_density[1], 0.0)


def leave_one_out(
    scores: np.ndarray,
    member: np.ndarray,
    *,
    n_shadows: int,
    seed: int | np.random.SeedSequence,
) -> np.ndarray:
    """Attack each model in turn, using ``n_shadows`` of the others as shadows."""
    n_models = len(scores)
    if n_shadows > n_models - 1:
        raise ValueError(f"only {n_models - 1} shadows are available per model")
    rng = np.random.default_rng(seed)
    ratios = np.zeros_like(scores)
    for k in range(n_models):
        others = np.delete(np.arange(n_models), k)
        chosen = np.sort(rng.choice(others, n_shadows, replace=False))
        ratios[k] = log_likelihood_ratio(scores[k], scores[chosen], member[chosen])
    return ratios


def flag_rates(
    ratios: np.ndarray, member: np.ndarray, event: np.ndarray, fpr: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return how often each patient is flagged when a member, and when not.

    One threshold per status is set at ``fpr`` over all non-member (patient, model) pairs.
    """
    flagged = np.zeros_like(member)
    for status in np.unique(event):
        rows = event == status
        outside = ratios[:, rows][~member[:, rows]]
        threshold = threshold_at_fpr(outside, fpr)
        if threshold is None:
            raise ValueError(f"too few non-member pairs for FPR {fpr}")
        flagged[:, rows] = ratios[:, rows] > threshold
    with np.errstate(invalid="ignore"):
        return (
            (flagged & member).sum(axis=0) / member.sum(axis=0),
            (flagged & ~member).sum(axis=0) / (~member).sum(axis=0),
        )


def audit_model(
    model: SurvivalModel,
    cohort: Cohort,
    split: Split,
    *,
    fit: Callable[[Cohort], SurvivalModel],
    seed: int | np.random.SeedSequence,
    n_shadows: int = 128,
) -> pd.DataFrame:
    """Audit one trained model, patient by patient.

    ``cohort`` holds the training patients and patients the model never saw; ``split``
    says which are which. ``fit`` must be the recipe that produced ``model``: same
    algorithm, same settings. Shadows are trained on as many patients as the model was,
    because a model trained on fewer patients overfits more and would not be comparable.

    - ``log_ratio``: evidence that this model was trained on the patient.
    - ``exposure``: share of non-member (patient, shadow) pairs of the same status with at
      least as much evidence. Near 0, the patient stands out. Over non-members it should
      be spread evenly between 0 and 1, which is worth checking on the output.
    """
    train_fraction = len(split.train_ids) / len(cohort)
    if n_shadows * min(train_fraction, 1 - train_fraction) < _MIN_SHADOWS_PER_SIDE:
        raise ValueError(
            "too few patients on one side of the split to compare models trained with "
            "and without each patient; without held-out patients, use audit_recipe"
        )
    train_seed, choice_seed = _as_sequence(seed).spawn(2)
    shadows = train_shadows(
        cohort, n_shadows, seed=train_seed, fit=fit, train_fraction=train_fraction
    )
    scores, member = shadows.scores["risk"], shadows.member
    log_ratio = log_likelihood_ratio(centred_risk(model, cohort), scores, member)
    ratios = leave_one_out(scores, member, n_shadows=n_shadows - 1, seed=choice_seed)

    exposure = np.zeros(len(cohort))
    for status in np.unique(cohort.event):
        rows = cohort.event == status
        outside = np.sort(ratios[:, rows][~member[:, rows]])
        at_least = len(outside) - np.searchsorted(outside, log_ratio[rows])
        exposure[rows] = (1 + at_least) / (1 + len(outside))
    return pd.DataFrame(
        {
            "patient_id": cohort.patient_id,
            "event": cohort.event,
            "member": np.isin(cohort.patient_id, split.train_ids),
            "log_ratio": log_ratio,
            "exposure": exposure,
        }
    )


def audit_recipe(
    cohort: Cohort,
    *,
    fit: Callable[[Cohort], SurvivalModel],
    seed: int | np.random.SeedSequence,
    n_models: int = 128,
    fpr: float = 0.01,
) -> pd.DataFrame:
    """Audit a way of training models, when no held-out patient is available.

    Models are trained on random halves of ``cohort``. ``flag_rate_in`` and
    ``flag_rate_out`` say how often they give each patient away at ``fpr``, when trained
    on them and when not. A model trained on the whole cohort sees twice as many
    patients, and usually overfits less than these.
    """
    train_seed, choice_seed = _as_sequence(seed).spawn(2)
    shadows = train_shadows(cohort, n_models, seed=train_seed, fit=fit)
    ratios = leave_one_out(
        shadows.scores["risk"], shadows.member, n_shadows=n_models - 1, seed=choice_seed
    )
    rate_in, rate_out = flag_rates(ratios, shadows.member, cohort.event, fpr)
    return pd.DataFrame(
        {
            "patient_id": cohort.patient_id,
            "event": cohort.event,
            "flag_rate_in": rate_in,
            "flag_rate_out": rate_out,
        }
    )


def _as_sequence(seed: int | np.random.SeedSequence) -> np.random.SeedSequence:
    if isinstance(seed, np.random.SeedSequence):
        return seed
    return np.random.SeedSequence(seed)
