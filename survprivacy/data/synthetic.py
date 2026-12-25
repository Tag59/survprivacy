"""Synthetic cohort with known ground truth.

Survival times follow a Weibull proportional hazards model, so a Cox model is correctly
specified and its coefficients can be compared with ``COEFFICIENTS``. The values are
arbitrary: they are not estimates from real patients.
"""

import numpy as np
import pandas as pd

from survprivacy.data.cohort import Cohort

COEFFICIENTS = {
    "age": 0.3,  # per 12 years
    "stage": 0.5,  # per stage above I
    "subtype_B": 0.3,  # reference: subtype A
    "subtype_rare": 0.8,
    "gene_01": 0.4,
    "gene_02": -0.3,
    "gene_03": 0.2,
}
RARE_SUBTYPE = "rare"

_SUBTYPES, _SUBTYPE_SHARES = ["A", "B", RARE_SUBTYPE], [0.65, 0.30, 0.05]
_STAGES, _STAGE_SHARES = ["I", "II", "III", "IV"], [0.2, 0.5, 0.25, 0.05]
_WEIBULL_SHAPE, _WEIBULL_SCALE_MONTHS = 1.3, 120.0
_GENE_CORRELATION = 0.4
_DAYS_PER_MONTH = 30.4375


def generate_cohort(
    n: int = 400,
    *,
    n_genes: int = 10,
    censoring: float = 0.6,
    whole_days: bool = False,
    seed: int | np.random.SeedSequence,
) -> Cohort:
    """Draw ``n`` patients, a fraction ``censoring`` of whom are censored.

    Only the first three genes affect survival. Censoring times are uniform and
    independent of the covariates; their range is set on the drawn sample so that the
    realised censoring fraction matches the request.

    Times are in months, or rounded up to whole days with ``whole_days``, as in clinical
    records: several patients can then share a date.
    """
    if not 0 < censoring < 1:
        raise ValueError("censoring must be strictly between 0 and 1")
    if n_genes < 3:
        raise ValueError("n_genes must be at least 3")
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(60, 12, n), 25, 90)
    stage = rng.choice(len(_STAGES), n, p=_STAGE_SHARES)
    subtype = rng.choice(_SUBTYPES, n, p=_SUBTYPE_SHARES)
    shared = rng.normal(size=(n, 1))
    genes = np.sqrt(_GENE_CORRELATION) * shared + np.sqrt(
        1 - _GENE_CORRELATION
    ) * rng.normal(size=(n, n_genes))

    covariates = pd.DataFrame(
        {
            "age": (age - 60) / 12,
            "stage": stage.astype(float),
            "subtype_B": (subtype == "B").astype(float),
            "subtype_rare": (subtype == RARE_SUBTYPE).astype(float),
        }
        | {f"gene_{i + 1:02d}": genes[:, i] for i in range(n_genes)}
    )
    true_risk = sum(beta * covariates[name] for name, beta in COEFFICIENTS.items())
    true_risk = true_risk.to_numpy()

    unit_hazard_time = rng.exponential(size=n) * np.exp(-true_risk)
    death = _WEIBULL_SCALE_MONTHS * unit_hazard_time ** (1 / _WEIBULL_SHAPE)
    # Censoring is limit * u, so a patient is censored when death / u > limit.
    u = 1 - rng.uniform(size=n)
    limit = np.quantile(death / u, 1 - censoring)
    censored_at = limit * u

    time = np.minimum(death, censored_at)
    if whole_days:
        time = np.ceil(time * _DAYS_PER_MONTH)

    return Cohort(
        covariates=covariates,
        time=time,
        event=death <= censored_at,
        patient_id=np.array([f"SYN-{i:05d}" for i in range(n)]),
        groups=pd.DataFrame(
            {
                "stage": np.array(_STAGES)[stage],
                "subtype": subtype,
                "age_band": np.where(age < 50, "<50", np.where(age < 70, "50-69", "70+")),
            }
        ),
        true_risk=true_risk,
    )
