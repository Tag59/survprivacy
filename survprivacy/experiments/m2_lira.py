"""M2a: LiRA against a shared threshold, Cox models on synthetic cohorts.

Usage: python -m survprivacy.experiments.m2_lira [--replay]

Each seed draws one cohort and trains many models on random halves of it. Every model is
attacked in turn with the others as shadows. Fresh seeds are drawn unless --replay is
given, which reuses those of the published files.
"""

import argparse
import json
import os
import secrets
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from survprivacy.attacks.evaluation import tpr_at_fpr
from survprivacy.attacks.lira import flag_rates, leave_one_out
from survprivacy.attacks.shadow import train_shadows
from survprivacy.experiments.common import (
    FPR_GRID,
    FPR_TARGETS,
    STATUSES,
    Setting,
    count_convergence_warnings,
    draw_cohorts,
    run_seeds,
)
from survprivacy.experiments.plots import AQUA, BLUE, ORANGE, draw_roc_panels
from survprivacy.models import CoxPH
from survprivacy.results import MIN_SEEDS

SETTINGS = [Setting(g, c) for g in (10, 100) for c in (0.6, 0.86)]
LINES = {
    "threshold_likelihood": ("Shared threshold on V (M1)", BLUE),
    "lira_likelihood": ("LiRA on V", ORANGE),
    "lira_risk": ("LiRA on risk score", AQUA),
}


def _one_seed(
    seed: int,
    setting: Setting,
    n: int,
    n_reference: int,
    n_models: int,
    shadow_counts: tuple[int, ...],
) -> dict:
    cohort_seed, train_seed, choice_seed = np.random.SeedSequence(seed).spawn(3)
    cohort, reference = draw_cohorts(setting, n, n_reference, cohort_seed)
    shadows, unconverged = count_convergence_warnings(
        lambda: train_shadows(
            cohort,
            n_models,
            seed=train_seed,
            fit=lambda train: CoxPH(setting.penalizer).fit(train),
            reference=reference,
        )
    )
    member, most = shadows.member, max(shadow_counts)

    def lira(score: str, count: int) -> np.ndarray:
        return leave_one_out(
            shadows.scores[score], member, n_shadows=count, seed=choice_seed
        )

    attacks = {f"threshold_{name}": shadows.scores[name] for name in shadows.scores}
    attacks[f"lira_likelihood_k{most}"] = lira("likelihood", most)
    attacks |= {f"lira_risk_k{count}": lira("risk", count) for count in shadow_counts}

    values, counts, curves = {}, {"unconverged_fits": unconverged}, {}
    rates = flag_rates(attacks[f"lira_risk_k{most}"], member, cohort.event, fpr=0.01)
    for status, died in STATUSES.items():
        rows = cohort.event == died
        inside, outside = member[:, rows], ~member[:, rows]
        counts[f"patients_{status}"] = int(rows.sum())
        counts[f"nonmember_pairs_{status}"] = int(outside.sum())
        for label, fpr in FPR_TARGETS.items():
            for name, score in attacks.items():
                part = score[:, rows]
                values[f"tpr_at_{label}_{name}_{status}"] = tpr_at_fpr(
                    part[inside], part[outside], fpr
                ).tpr
        lira_tpr = values[f"tpr_at_1pct_lira_risk_k{most}_{status}"]
        base_tpr = values[f"tpr_at_1pct_threshold_likelihood_{status}"]
        values[f"gain_at_1pct_lira_risk_over_threshold_{status}"] = lira_tpr - base_tpr
        for side, rate in zip(("in", "out"), rates, strict=True):
            values[f"share_flagged_half_the_time_{side}_{status}"] = float(
                (rate[rows] >= 0.5).mean()
            )
        for line in LINES:
            name = line if line in attacks else f"{line}_k{most}"
            part = attacks[name][:, rows]
            curves[f"{line}_{status}"] = [
                tpr_at_fpr(part[inside], part[outside], fpr).tpr for fpr in FPR_GRID
            ]
    return {"values": values, "counts": counts, "curves": curves}


def run_lira(
    setting: Setting,
    seeds: list[int],
    *,
    n: int = 400,
    n_reference: int = 4_000,
    n_models: int = 128,
    shadow_counts: tuple[int, ...] = (16, 64, 127),
    jobs: int = 1,
) -> dict:
    sizes = {
        "n": n,
        "n_reference": n_reference,
        "n_models": n_models,
        "shadow_counts": shadow_counts,
    }
    one_seed = partial(_one_seed, setting=setting, **sizes)
    config = asdict(setting) | sizes
    return run_seeds(one_seed, f"m2_lira_{setting.slug}", seeds, config, jobs)


def draw_figure(sources: list[Path], path: Path) -> None:
    draw_roc_panels(
        sources,
        path,
        LINES,
        note=lambda c: (
            f"Synthetic cohorts of {c['n']} patients, {c['n_models']} models each, "
            "rates over (patient, model) pairs"
        ),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--replay", action="store_true", help="reuse published seeds")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--figure", type=Path, default=Path("docs/figures/m2_lira.png"))
    parser.add_argument("--jobs", type=int, default=min(10, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if args.n_seeds < MIN_SEEDS:
        parser.error(f"at least {MIN_SEEDS} seeds are needed")

    outputs = [args.output_dir / f"m2_lira_{s.slug}.json" for s in SETTINGS]
    seeds = [secrets.randbits(32) for _ in range(args.n_seeds)]
    if args.replay:
        seeds = json.loads(outputs[0].read_text("utf-8"))["seeds"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for setting, output in zip(SETTINGS, outputs, strict=True):
        result = run_lira(setting, seeds, jobs=args.jobs)
        text = json.dumps(result, separators=(",", ":")) + "\n"
        output.write_text(text, "utf-8")
        print(f"wrote {output}")
    draw_figure(outputs, args.figure)
    print(f"wrote {args.figure}")


if __name__ == "__main__":
    main()
