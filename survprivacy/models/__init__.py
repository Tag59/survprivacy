"""Survival models behind one common interface."""

from survprivacy.models.base import SurvivalModel
from survprivacy.models.coxph import CoxPH

__all__ = ["CoxPH", "SurvivalModel"]
