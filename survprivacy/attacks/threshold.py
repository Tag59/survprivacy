"""Threshold attack: one score per patient, judged against similar non-members."""

import numpy as np
import pandas as pd

from survprivacy.attacks.signals import AuditableModel, compute_signals
from survprivacy.data.cohort import Cohort


def score_patients(
    model: AuditableModel, cohort: Cohort, reference: Cohort
) -> pd.DataFrame:
    """Return the signals of each patient, plus their ``exposure``.

    ``exposure`` is the share of non-members with the same status (deceased or censored)
    whose likelihood signal is at least as high. Near 0, the patient stands out. The
    patient is counted too, so the value is never 0: with n non-members it cannot go
    below 1 / (n + 1).

    ``reference`` must come from the same population and contain no training patient.
    """
    scores = compute_signals(model, cohort, reference)
    others = compute_signals(model, reference, reference)
    scores["exposure"] = np.nan
    for status in (True, False):
        rows = scores["event"] == status
        same = np.sort(others.loc[others["event"] == status, "likelihood"])
        at_least = len(same) - np.searchsorted(same, scores.loc[rows, "likelihood"])
        scores.loc[rows, "exposure"] = (1 + at_least) / (1 + len(same))
    return scores
