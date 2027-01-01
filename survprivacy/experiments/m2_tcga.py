"""M2c: LiRA against Cox and DeepSurv on TCGA-BRCA.

Usage: python -m survprivacy.experiments.m2_tcga [--replay]

Needs the data (python -m survprivacy.data.gdc --yes) and PyTorch. There is one real
cohort: seeds change the splits and the starting weights, never the patients. The spread
therefore says nothing about what another hospital would see.
"""

import argparse
import json
import os
import secrets
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np

from survprivacy.attacks.shadow import train_shadows
from survprivacy.data.cohort import Cohort
from survprivacy.data.gdc import DEFAULT_FOLDER
from survprivacy.data.tcga import load_tcga
from survprivacy.experiments.common import count_convergence_warnings, run_seeds
from survprivacy.experiments.m2_lira import measure
from survprivacy.experiments.plots import AQUA, BLUE, draw_roc_panels
from survprivacy.models import CoxPH, SurvivalModel
from survprivacy.models.gene_selection import TopVarianceGenes
from survprivacy.results import MIN_GROUP, MIN_SEEDS

LINES = {
    "threshold_risk": ("Shared threshold on risk score", BLUE),
    "lira_risk": ("LiRA on risk score", AQUA),
}


@dataclass(frozen=True)
class CoxRecipe:
    n_genes: int
    penalizer: float

    def __call__(self, cohort: Cohort) -> SurvivalModel:
        return TopVarianceGenes(CoxPH(self.penalizer), self.n_genes).fit(cohort)


def _load() -> Cohort:
    return load_tcga()[0]


def _one_seed(
    seed: int,
    recipe: Callable[[Cohort], SurvivalModel],
    load: Callable[[], Cohort],
    n_models: int,
    shadow_counts: tuple[int, ...],
) -> dict:
    cohort = load()
    train_seed, choice_seed = np.random.SeedSequence(seed).spawn(2)
    shadows, unconverged = count_convergence_warnings(
        lambda: train_shadows(cohort, n_models, seed=train_seed, fit=recipe)
    )
    found = measure(
        shadows,
        shadow_counts,
        choice_seed,
        time=cohort.time,
        min_group=MIN_GROUP,
        lines=LINES,
    )
    counts = {"unconverged_fits": unconverged} | found.counts
    return {"values": found.values, "counts": counts, "curves": found.curves}


def run_tcga(
    label: str,
    recipe: Callable[[Cohort], SurvivalModel],
    seeds: list[int],
    *,
    load: Callable[[], Cohort] = _load,
    n_models: int = 128,
    shadow_counts: tuple[int, ...] = (16, 64, 127),
    jobs: int = 1,
    packages: tuple[str, ...] = (),
    **source,
) -> dict:
    sizes = {"n_models": n_models, "shadow_counts": shadow_counts}
    config = {
        "label": label,
        "recipe": asdict(recipe),
        "variance_over": "splits and starting weights, on one real cohort",
    }
    return run_seeds(
        partial(_one_seed, recipe=recipe, load=load, **sizes),
        f"m2_tcga_{label}",
        seeds,
        config | sizes | source,
        jobs,
        packages=packages,
        real_patients=True,
    )


def draw_figure(sources: list[Path], path: Path) -> None:
    def title(config: dict) -> str:
        model = "Cox" if config["label"].startswith("cox") else "DeepSurv"
        return f"{model}, {config['recipe']['n_genes']} genes"

    draw_roc_panels(
        sources,
        path,
        LINES,
        note=lambda c: (
            f"TCGA-BRCA, one cohort, {c['n_models']} models per seed, "
            "rates over (patient, model) pairs"
        ),
        title=title,
    )


def main(argv: list[str] | None = None) -> None:
    from survprivacy.models.deepsurv import DeepSurvRecipe

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--replay", action="store_true", help="reuse published seeds")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--figure", type=Path, default=Path("docs/figures/m2_tcga.png"))
    # Each process holds the full expression matrix, about 1 GB at peak.
    parser.add_argument("--jobs", type=int, default=min(5, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if args.n_seeds < MIN_SEEDS:
        parser.error(f"at least {MIN_SEEDS} seeds are needed")

    recipes = {f"cox_g{g}": CoxRecipe(g, penalizer=0.1) for g in (100, 300)} | {
        f"deepsurv_g{g}": DeepSurvRecipe(n_genes=g, device="cpu") for g in (100, 300)
    }
    outputs = [args.output_dir / f"m2_tcga_{label}.json" for label in recipes]
    seeds = [secrets.randbits(32) for _ in range(args.n_seeds)]
    if args.replay:
        seeds = json.loads(outputs[0].read_text("utf-8"))["seeds"]
    manifest = json.loads((DEFAULT_FOLDER / "manifest.json").read_text("utf-8"))
    _load()  # builds the cache once, before several processes need it
    for (label, recipe), output in zip(recipes.items(), outputs, strict=True):
        result = run_tcga(
            label,
            recipe,
            seeds,
            jobs=args.jobs,
            packages=("torch",) if label.startswith("deepsurv") else (),
            data_release=manifest["data_release"],
        )
        output.write_text(json.dumps(result, separators=(",", ":")) + "\n", "utf-8")
        print(f"wrote {output}", flush=True)
    draw_figure(outputs, args.figure)
    print(f"wrote {args.figure}")


if __name__ == "__main__":
    main()
