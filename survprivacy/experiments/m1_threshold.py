"""M1: threshold attack on Cox models, synthetic cohorts, over several seeds.

Usage: python -m survprivacy.experiments.m1_threshold [--replay]

Writes one result file per setting to results/ and the figure to docs/figures/. Fresh
seeds are drawn unless --replay is given, which reuses those of the existing files.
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
from survprivacy.attacks.signals import compute_signals
from survprivacy.attacks.stability import repeated_audit
from survprivacy.experiments.common import (
    FPR_GRID,
    FPR_TARGETS,
    STATUSES,
    Setting,
    count_convergence_warnings,
    draw_cohorts,
    run_seeds,
)
from survprivacy.experiments.plots import (
    AQUA,
    BLUE,
    MUTED,
    ORANGE,
    draw_roc_panels,
)
from survprivacy.metrics import concordance
from survprivacy.models import CoxPH
from survprivacy.results import MIN_SEEDS

SCORES = ("likelihood", "partial")
SETTINGS = [Setting(g, c) for g in (10, 100) for c in (0.6, 0.86)]
STABILITY_SETTING = Setting(100, 0.86)


def _threshold_one_seed(
    seed: int, setting: Setting, n_train: int, n_reference: int
) -> dict:
    train, reference = draw_cohorts(setting, n_train, n_reference, seed)
    model, unconverged = count_convergence_warnings(
        lambda: CoxPH(setting.penalizer).fit(train)
    )
    members = compute_signals(model, train, reference)
    others = compute_signals(model, reference, reference)

    values = {
        "c_index_train": concordance(train, model.predict_risk(train.covariates)),
        "c_index_unseen": concordance(
            reference, model.predict_risk(reference.covariates)
        ),
    }
    counts, curves = {"unconverged_fits": unconverged}, {}
    for status, died in STATUSES.items():
        m, o = members[members["event"] == died], others[others["event"] == died]
        counts |= {f"members_{status}": len(m), f"nonmembers_{status}": len(o)}
        for score in SCORES:
            for label, fpr in FPR_TARGETS.items():
                point = tpr_at_fpr(m[score], o[score], fpr)
                values[f"tpr_at_{label}_{score}_{status}"] = point.tpr
            curves[f"{score}_{status}"] = [
                tpr_at_fpr(m[score], o[score], fpr).tpr for fpr in FPR_GRID
            ]
        values[f"date_match_tpr_{status}"] = float(m["date_match"].mean())
        values[f"date_match_fpr_{status}"] = float(o["date_match"].mean())
    return {"values": values, "counts": counts, "curves": curves}


def _stability_one_seed(
    seed: int, setting: Setting, n: int, n_reference: int, n_splits: int, fpr: float
) -> dict:
    cohort_seed, split_seed = np.random.SeedSequence(seed).spawn(2)
    cohort, reference = draw_cohorts(setting, n, n_reference, cohort_seed)
    audit, unconverged = count_convergence_warnings(
        lambda: repeated_audit(
            cohort,
            reference,
            n_splits=n_splits,
            fpr=fpr,
            seed=split_seed,
            fit=lambda train: CoxPH(setting.penalizer).fit(train),
        )
    )
    values, counts = {}, {"unconverged_fits": unconverged}
    for status, died in STATUSES.items():
        rows = audit[audit["event"] == died]
        counts[f"patients_{status}"] = len(rows)
        for side in ("in", "out"):
            rate = rows[f"rate_{side}"].dropna()
            values[f"mean_flag_rate_{side}_{status}"] = float(rate.mean())
            values[f"share_flagged_half_the_time_{side}_{status}"] = float(
                (rate >= 0.5).mean()
            )
    return {"values": values, "counts": counts, "curves": {}}


def run_threshold(
    setting: Setting,
    seeds: list[int],
    *,
    n_train: int = 200,
    n_reference: int = 12_000,
    jobs: int = 1,
) -> dict:
    """Attack one model per seed; each seed draws a new cohort."""
    sizes = {"n_train": n_train, "n_reference": n_reference}
    one_seed = partial(_threshold_one_seed, setting=setting, **sizes)
    config = asdict(setting) | sizes
    return run_seeds(one_seed, f"m1_threshold_{setting.slug}", seeds, config, jobs)


def run_stability(
    setting: Setting,
    seeds: list[int],
    *,
    n: int = 400,
    n_reference: int = 4_000,
    n_splits: int = 100,
    fpr: float = 0.01,
    jobs: int = 1,
) -> dict:
    """Audit one cohort per seed with many models trained on random halves."""
    sizes = {"n": n, "n_reference": n_reference, "n_splits": n_splits, "fpr": fpr}
    one_seed = partial(_stability_one_seed, setting=setting, **sizes)
    config = asdict(setting) | sizes
    return run_seeds(one_seed, f"m1_stability_{setting.slug}", seeds, config, jobs)


LINES = {
    "likelihood": ("V: full likelihood", BLUE),
    "partial": ("P: partial likelihood", ORANGE),
}


def _add_date_match(axis, result: dict, status: str) -> None:
    axis.plot(
        result["metrics"][f"date_match_fpr_{status}"]["mean"],
        result["metrics"][f"date_match_tpr_{status}"]["mean"],
        marker="D",
        ms=8,
        ls="none",
        mec="white",
        mew=1.5,
        color=AQUA,
        label="B: stored dates",
        clip_on=False,
        zorder=5,
    )
    if status == "censored":
        axis.text(
            0.96,
            0.05,
            "P is 0 for every censored patient",
            transform=axis.transAxes,
            ha="right",
            fontsize=8,
            color=MUTED,
        )


def draw_figure(sources: list[Path], path: Path) -> None:
    """Draw TPR against FPR, one column per setting, one row per status."""
    draw_roc_panels(
        sources,
        path,
        LINES,
        note=lambda c: f"Synthetic cohorts, {c['n_train']} training patients",
        decorate=_add_date_match,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--replay", action="store_true", help="reuse published seeds")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--figure", type=Path, default=Path("docs/figures/m1_threshold.png")
    )
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if args.n_seeds < MIN_SEEDS:
        parser.error(f"at least {MIN_SEEDS} seeds are needed")

    def output(name: str) -> Path:
        return args.output_dir / f"{name}.json"

    seeds = [secrets.randbits(32) for _ in range(args.n_seeds)]
    if args.replay:
        published = output(f"m1_threshold_{SETTINGS[0].slug}")
        seeds = json.loads(published.read_text("utf-8"))["seeds"]

    results = [run_threshold(s, seeds, jobs=args.jobs) for s in SETTINGS]
    # Each stability seed trains 100 models, so half of the seeds are used.
    half = seeds[: max(MIN_SEEDS, len(seeds) // 2)]
    results.append(run_stability(STABILITY_SETTING, half, jobs=args.jobs))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for result in results:
        text = json.dumps(result, separators=(",", ":")) + "\n"
        output(result["name"]).write_text(text, "utf-8")
        print(f"wrote {output(result['name'])}")
    draw_figure([output(r["name"]) for r in results[:-1]], args.figure)
    print(f"wrote {args.figure}")


if __name__ == "__main__":
    main()
