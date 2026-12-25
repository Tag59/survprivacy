"""How often each patient is flagged, over many models trained on random halves.

A patient flagged whether or not they were in the training set is simply unusual. Real
exposure is being flagged as a member and not otherwise, so both rates are returned.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from survprivacy.attacks.evaluation import threshold_at_fpr
from survprivacy.attacks.signals import AuditableModel, compute_signals
from survprivacy.data.cohort import Cohort
from survprivacy.data.split import random_split


def repeated_audit(
    cohort: Cohort,
    reference: Cohort,
    *,
    n_splits: int,
    fpr: float,
    seed: int | np.random.SeedSequence,
    fit: Callable[[Cohort], AuditableModel],
) -> pd.DataFrame:
    """Train ``n_splits`` models on random halves of ``cohort`` and flag every patient.

    The likelihood signal is compared with a threshold set at ``fpr`` on the reference
    patients of the same status. The threshold is common to all patients: calibrating it
    per patient is what LiRA adds.
    """
    if not isinstance(seed, np.random.SeedSequence):
        seed = np.random.SeedSequence(seed)
    flagged = np.zeros((n_splits, len(cohort)), dtype=bool)
    member = np.zeros_like(flagged)
    for k, split_seed in enumerate(seed.spawn(n_splits)):
        split = random_split(cohort, 0.5, seed=split_seed)
        train, _ = split.apply(cohort)
        model = fit(train)
        member[k] = np.isin(cohort.patient_id, split.train_ids)
        signal = compute_signals(model, cohort, reference)["likelihood"].to_numpy()
        others = compute_signals(model, reference, reference)["likelihood"].to_numpy()
        for status in (True, False):
            threshold = threshold_at_fpr(others[reference.event == status], fpr)
            if threshold is None:
                raise ValueError(f"too few non-members in the reference for FPR {fpr}")
            rows = cohort.event == status
            flagged[k, rows] = signal[rows] > threshold

    n_in = member.sum(axis=0)
    n_out = n_splits - n_in
    with np.errstate(invalid="ignore"):
        return pd.DataFrame(
            {
                "patient_id": cohort.patient_id,
                "event": cohort.event,
                "n_in": n_in,
                "rate_in": (flagged & member).sum(axis=0) / n_in,
                "n_out": n_out,
                "rate_out": (flagged & ~member).sum(axis=0) / n_out,
            }
        )
