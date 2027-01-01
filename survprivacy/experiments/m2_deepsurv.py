"""M2c: LiRA against DeepSurv on the synthetic cohorts already used for Cox in M2a.

Usage: python -m survprivacy.experiments.m2_deepsurv

Seeds are read from the M2a results, so both models are trained on the same patients and
can be compared seed by seed. Needs PyTorch. Training runs on CPU, one thread per seed.
"""

import argparse
import json
import os
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from survprivacy.attacks.shadow import train_shadows
from survprivacy.experiments.common import Setting, draw_cohorts, run_seeds
from survprivacy.experiments.m2_lira import SETTINGS, measure
from survprivacy.models.deepsurv import DeepSurvRecipe


def _one_seed(
    seed: int,
    setting: Setting,
    recipe: DeepSurvRecipe,
    n: int,
    n_reference: int,
    n_models: int,
    shadow_counts: tuple[int, ...],
) -> dict:
    cohort_seed, train_seed, choice_seed = np.random.SeedSequence(seed).spawn(3)
    cohort, reference = draw_cohorts(setting, n, n_reference, cohort_seed)
    shadows = train_shadows(
        cohort, n_models, seed=train_seed, fit=recipe, reference=reference
    )
    return asdict(measure(shadows, shadow_counts, choice_seed, time=cohort.time))


def run_deepsurv(
    setting: Setting,
    seeds: list[int],
    *,
    n: int = 400,
    n_reference: int = 4_000,
    n_models: int = 128,
    shadow_counts: tuple[int, ...] = (16, 64, 127),
    jobs: int = 1,
) -> dict:
    recipe = DeepSurvRecipe(device="cpu")
    sizes = {
        "n": n,
        "n_reference": n_reference,
        "n_models": n_models,
        "shadow_counts": shadow_counts,
    }
    config = {
        "n_genes": setting.n_genes,
        "censoring": setting.censoring,
        "model": "deepsurv",
        "recipe": asdict(recipe),
    }
    return run_seeds(
        partial(_one_seed, setting=setting, recipe=recipe, **sizes),
        f"m2_deepsurv_{setting.slug}",
        seeds,
        config | sizes,
        jobs,
        packages=("torch",),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=min(10, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    for setting in SETTINGS:
        published = Path("results") / f"m2_lira_{setting.slug}.json"
        seeds = json.loads(published.read_text("utf-8"))["seeds"]
        result = run_deepsurv(setting, seeds, jobs=args.jobs)
        output = args.output_dir / f"m2_deepsurv_{setting.slug}.json"
        output.write_text(json.dumps(result, separators=(",", ":")) + "\n", "utf-8")
        print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
