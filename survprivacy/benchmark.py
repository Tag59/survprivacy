"""Reference c-index of the Cox model on synthetic cohorts, over several seeds.

Usage: python -m survprivacy.benchmark --output results/m0_coxph_synthetic.json

Each seed draws a new cohort and a new split, so the reported spread covers both.
Without --seeds, fresh seeds are drawn and recorded; pass them back to replay a run.
"""

import argparse
import json
import platform
import secrets
from importlib.metadata import version
from pathlib import Path

import numpy as np

from survprivacy.data.split import random_split
from survprivacy.data.synthetic import generate_cohort
from survprivacy.metrics import concordance
from survprivacy.models import CoxPH
from survprivacy.results import build_result, render_table


def run_benchmark(
    seeds: list[int],
    *,
    name: str = "coxph_synthetic",
    n: int = 400,
    n_genes: int = 10,
    censoring: float = 0.6,
    out_fraction: float = 0.3,
    penalizer: float = 0.01,
) -> dict:
    """Return a publishable result with train, test and oracle c-indices.

    The oracle ranks test patients by their true risk: on average, no model can do
    better on patients it has not seen.
    """
    values = {"c_index_train": [], "c_index_test": [], "c_index_oracle": []}
    for seed in seeds:
        cohort_seed, split_seed = np.random.SeedSequence(seed).spawn(2)
        cohort = generate_cohort(
            n, n_genes=n_genes, censoring=censoring, seed=cohort_seed
        )
        train, test = random_split(cohort, out_fraction, seed=split_seed).apply(cohort)
        model = CoxPH(penalizer).fit(train)
        for metric, part in (("c_index_train", train), ("c_index_test", test)):
            values[metric].append(concordance(part, model.predict_risk(part.covariates)))
        values["c_index_oracle"].append(concordance(test, test.true_risk))

    config = {
        "n": n,
        "n_genes": n_genes,
        "censoring": censoring,
        "out_fraction": out_fraction,
        "penalizer": penalizer,
    }
    return build_result(name, seeds, values, config)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seeds", type=int, nargs="+", help="replay these seeds")
    seeds.add_argument("--n-seeds", type=int, default=10, help="draw this many seeds")
    parser.add_argument("--n", type=int, default=400, help="patients per cohort")
    parser.add_argument("--output", type=Path, help="write the result as JSON")
    args = parser.parse_args(argv)

    chosen = args.seeds or [secrets.randbits(32) for _ in range(args.n_seeds)]
    name = args.output.stem if args.output else "coxph_synthetic"
    result = run_benchmark(chosen, name=name, n=args.n)
    packages = ("lifelines", "numpy", "pandas")
    result["environment"] = {"python": platform.python_version()} | {
        package: version(package) for package in packages
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    print(render_table(result))


if __name__ == "__main__":
    main()
