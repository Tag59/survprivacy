"""The cohort container shared by every loader, model and attack."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, eq=False)
class Cohort:
    """Right-censored survival data, one row per patient.

    ``covariates`` is the numeric model input. ``groups`` holds the raw categories used
    to break results down by subgroup; models never see it. ``true_risk`` is the true
    log hazard ratio, known only for synthetic cohorts.
    """

    covariates: pd.DataFrame
    time: np.ndarray
    event: np.ndarray  # True: death observed. False: censored.
    patient_id: np.ndarray
    groups: pd.DataFrame
    true_risk: np.ndarray | None = None

    def __post_init__(self) -> None:
        fields = [self.covariates, self.time, self.event, self.patient_id, self.groups]
        if self.true_risk is not None:
            fields.append(self.true_risk)
        if len({len(field) for field in fields}) != 1:
            raise ValueError("all cohort fields must have the same length")
        if len(np.unique(self.patient_id)) != len(self.patient_id):
            raise ValueError("patient_id must be unique")
        if self.event.dtype != bool:
            raise ValueError("event must be a boolean array")
        if not np.all(np.isfinite(self.time) & (self.time >= 0)):
            raise ValueError("time must be finite and non-negative")
        if not np.isfinite(self.covariates.to_numpy(dtype=float)).all():
            raise ValueError("covariates must be finite; impute before building a cohort")

    def __len__(self) -> int:
        return len(self.patient_id)

    def subset(self, patient_ids: Sequence[str]) -> "Cohort":
        """Return the given patients, in the given order."""
        rows = pd.Index(self.patient_id).get_indexer(list(patient_ids))
        if (rows < 0).any():
            unknown = [p for p, row in zip(patient_ids, rows, strict=True) if row < 0]
            raise KeyError(f"unknown patients: {unknown[:5]}")
        return Cohort(
            covariates=self.covariates.iloc[rows].reset_index(drop=True),
            time=self.time[rows],
            event=self.event[rows],
            patient_id=self.patient_id[rows],
            groups=self.groups.iloc[rows].reset_index(drop=True),
            true_risk=None if self.true_risk is None else self.true_risk[rows],
        )
