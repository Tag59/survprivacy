"""What every experiment shares: settings, cohorts, and running over seeds."""

import multiprocessing
import os
import platform
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
from lifelines.exceptions import ConvergenceWarning

from survprivacy.data.cohort import Cohort
from survprivacy.data.synthetic import generate_cohort
from survprivacy.results import build_result

STATUSES = {"deceased": True, "censored": False}
FPR_TARGETS = {"1pct": 0.01, "0.1pct": 0.001}
FPR_GRID = np.geomspace(1e-3, 1, 25)


@dataclass(frozen=True)
class Setting:
    n_genes: int
    censoring: float
    penalizer: float = 0.01

    @property
    def slug(self) -> str:
        return f"g{self.n_genes}_c{round(100 * self.censoring)}"


def draw_cohorts(
    setting: Setting, n: int, n_reference: int, seed
) -> tuple[Cohort, Cohort]:
    pool = generate_cohort(
        n + n_reference,
        n_genes=setting.n_genes,
        censoring=setting.censoring,
        whole_days=True,
        seed=seed,
    )
    return pool.subset(pool.patient_id[:n]), pool.subset(pool.patient_id[n:])


def count_convergence_warnings(run: Callable):
    """Return the outcome of ``run`` and how many fits lifelines warned about."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outcome = run()
    # lifelines also warns about low variance; only failed convergence is counted.
    failed = [
        w
        for w in caught
        if issubclass(w.category, ConvergenceWarning) and "failed to" in str(w.message)
    ]
    return outcome, len(failed)


def run_seeds(
    one_seed: Callable,
    name: str,
    seeds: list[int],
    config: dict,
    jobs: int,
    *,
    packages: tuple[str, ...] = (),
    **extra,
) -> dict:
    """Run ``one_seed`` for each seed and gather a publishable result.

    ``packages`` are recorded with their versions, ``extra`` is added to the result.
    """
    if jobs == 1:
        outcomes = [one_seed(seed) for seed in seeds]
    else:
        # One BLAS thread per process: workers would otherwise compete for cores.
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(variable, "1")
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(jobs, mp_context=context) as pool:
            outcomes = list(pool.map(one_seed, seeds))

    def gather(field: str) -> dict[str, list]:
        return {key: [o[field][key] for o in outcomes] for key in outcomes[0][field]}

    values = gather("values")
    # A metric is published only if every seed could support it.
    missing = [key for key, per_seed in values.items() if None in per_seed]
    details = extra | {"not_resolvable": missing, "counts": gather("counts")}
    if curves := gather("curves"):
        details |= {"fpr_grid": FPR_GRID.tolist(), "curves": curves}
    resolved = {key: v for key, v in values.items() if key not in missing}
    result = build_result(name, seeds, resolved, config, **details)
    result["environment"] = {"python": platform.python_version()} | {
        package: version(package)
        for package in ("lifelines", "numpy", "pandas", *packages)
    }
    return result
