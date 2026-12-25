"""M1: threshold attack on Cox models, synthetic cohorts, over several seeds.

Usage: python -m survprivacy.experiments.m1_threshold [--replay]

Writes one result file per setting to results/ and the figure to docs/figures/. Fresh
seeds are drawn unless --replay is given, which reuses those of the existing files.
"""

import argparse
import json
import multiprocessing
import os
import platform
import secrets
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
from lifelines.exceptions import ConvergenceWarning
from matplotlib.figure import Figure

from survprivacy.attacks.evaluation import tpr_at_fpr
from survprivacy.attacks.signals import compute_signals
from survprivacy.attacks.stability import repeated_audit
from survprivacy.data.cohort import Cohort
from survprivacy.data.synthetic import generate_cohort
from survprivacy.figures import save_with_sources
from survprivacy.metrics import concordance
from survprivacy.models import CoxPH
from survprivacy.results import MIN_SEEDS, build_result

STATUSES = {"deceased": True, "censored": False}
SCORES = ("likelihood", "partial")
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


SETTINGS = [Setting(g, c) for g in (10, 100) for c in (0.6, 0.86)]
STABILITY_SETTING = Setting(100, 0.86)


def _draw(setting: Setting, n: int, n_reference: int, seed) -> tuple[Cohort, Cohort]:
    pool = generate_cohort(
        n + n_reference,
        n_genes=setting.n_genes,
        censoring=setting.censoring,
        whole_days=True,
        seed=seed,
    )
    return pool.subset(pool.patient_id[:n]), pool.subset(pool.patient_id[n:])


def _count_convergence_warnings(run: Callable):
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


def _threshold_one_seed(
    seed: int, setting: Setting, n_train: int, n_reference: int
) -> dict:
    train, reference = _draw(setting, n_train, n_reference, seed)
    model, unconverged = _count_convergence_warnings(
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
    cohort, reference = _draw(setting, n, n_reference, cohort_seed)
    audit, unconverged = _count_convergence_warnings(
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


def _run(one_seed: Callable, name: str, seeds: list[int], config: dict, jobs: int):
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
    details = {"not_resolvable": missing, "counts": gather("counts")}
    if curves := gather("curves"):
        details |= {"fpr_grid": FPR_GRID.tolist(), "curves": curves}
    resolved = {key: v for key, v in values.items() if key not in missing}
    result = build_result(name, seeds, resolved, config, **details)
    packages = ("lifelines", "numpy", "pandas")
    result["environment"] = {"python": platform.python_version()} | {
        package: version(package) for package in packages
    }
    return result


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
    return _run(one_seed, f"m1_threshold_{setting.slug}", seeds, config, jobs)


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
    return _run(one_seed, f"m1_stability_{setting.slug}", seeds, config, jobs)


_INK, _MUTED, _GRID = "#191919", "#666666", "#e6e6e6"
_LINES = {
    "likelihood": ("V: full likelihood", "#257de0"),
    "partial": ("P: partial likelihood", "#f47230"),
}
_MATCH = ("B: stored dates", "#00b894")
_FLOOR = 5e-4


def draw_figure(sources: list[Path], path: Path) -> None:
    """Draw TPR against FPR, one column per setting, one row per status."""
    results = [json.loads(source.read_text("utf-8")) for source in sources]
    figure = Figure(figsize=(3.1 * len(results) + 0.6, 6.6), layout="constrained")
    axes = figure.subplots(2, len(results), sharex=True, sharey=True, squeeze=False)
    for column, result in enumerate(results):
        grid = np.array(result["fpr_grid"])
        for row, status in enumerate(STATUSES):
            axis = axes[row][column]
            axis.plot([_FLOOR, 1], [_FLOOR, 1], color=_MUTED, lw=1, ls=(0, (3, 3)))
            for score, (label, color) in _LINES.items():
                curve = np.array(result["curves"][f"{score}_{status}"], dtype=float)
                mean, spread = curve.mean(axis=0), curve.std(axis=0, ddof=1)
                visible = np.where(mean > _FLOOR, mean, np.nan)
                axis.plot(grid, visible, color=color, lw=2, label=label)
                low = np.clip(mean - spread, _FLOOR, 1)
                high = np.clip(mean + spread, _FLOOR, 1)
                axis.fill_between(grid, low, high, color=color, alpha=0.15, lw=0)
            axis.plot(
                result["metrics"][f"date_match_fpr_{status}"]["mean"],
                result["metrics"][f"date_match_tpr_{status}"]["mean"],
                marker="D", ms=8, ls="none", mec="white", mew=1.5,
                color=_MATCH[1], label=_MATCH[0], clip_on=False, zorder=5,
            )  # fmt: skip
            if status == "censored":
                axis.text(
                    0.96, 0.05, "P is 0 for every censored patient",
                    transform=axis.transAxes, ha="right", fontsize=8, color=_MUTED,
                )  # fmt: skip
            axis.set(xscale="log", yscale="log", xlim=(1e-3, 1), ylim=(_FLOOR, 1.15))
            axis.grid(color=_GRID, lw=0.7)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(colors=_MUTED, labelsize=8, which="both")
            if row == 0:
                config = result["config"]
                axis.set_title(
                    f"{config['n_genes']} genes, {config['censoring']:.0%} censored",
                    fontsize=10, color=_INK,
                )  # fmt: skip
            if column == 0:
                axis.set_ylabel(f"{status.capitalize()}\nTrue positive rate", color=_INK)
            if row == 1:
                axis.set_xlabel("False positive rate", color=_INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="outside upper center", ncols=3, frameon=False, fontsize=9
    )
    config = results[0]["config"]
    figure.supxlabel(
        f"Synthetic cohorts, {config['n_train']} training patients, "
        f"{len(results[0]['seeds'])} seeds. Lines: mean; bands: ±1 SD; dashed: chance.",
        fontsize=8, color=_MUTED,
    )  # fmt: skip
    save_with_sources(figure, path, sources)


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
