"""Published results: per-seed values, their summary, and the rules they must meet.

A result is a JSON-ready dict. Standard deviations are sample standard deviations
(``ddof=1``) over seeds.
"""

import math
import statistics
from fnmatch import fnmatch

MIN_SEEDS = 5
MIN_GROUP = 10  # smallest group of real patients a published number may describe


def build_result(
    name: str,
    seeds: list[int],
    values: dict[str, list[float]],
    config: dict,
    **details: object,
) -> dict:
    """Summarise per-seed metric values, refusing anything that is not publishable.

    Optional ``details``: ``not_resolvable`` lists metrics the sample cannot support,
    ``counts`` and ``curves`` hold one entry per seed under each name, and
    ``real_patients`` marks results that must not describe small groups.
    """
    if len(set(seeds)) < MIN_SEEDS:
        raise ValueError(f"a result needs at least {MIN_SEEDS} distinct seeds")
    result = {
        "name": name,
        "config": config,
        "seeds": list(seeds),
        "metrics": {
            metric: {
                "per_seed": list(per_seed),
                "mean": statistics.fmean(per_seed),
                "std": statistics.stdev(per_seed),
            }
            for metric, per_seed in values.items()
        },
        **details,
    }
    if problems := validate_result(result):
        raise ValueError("; ".join(problems))
    return result


def validate_result(result: object) -> list[str]:
    """Return every reason why ``result`` must not be published (empty if none)."""
    if not isinstance(result, dict):
        return ["not a JSON object"]
    seeds, metrics = result.get("seeds"), result.get("metrics")
    if not isinstance(seeds, list) or not isinstance(metrics, dict) or not metrics:
        return ["needs a list of seeds and at least one metric"]
    problems = []
    if len(set(seeds)) < MIN_SEEDS or len(set(seeds)) != len(seeds):
        problems.append(f"needs at least {MIN_SEEDS} distinct seeds, got {seeds}")
    for name, metric in metrics.items():
        problems += [f"{name}: {p}" for p in _metric_problems(metric, len(seeds))]
    for field in ("counts", "curves"):
        for name, per_seed in result.get(field, {}).items():
            if len(per_seed) != len(seeds):
                problems.append(f"{field} {name}: needs one entry per seed")
    if result.get("real_patients"):
        problems += _small_group_problems(result.get("counts", {}))
    return problems


def _small_group_problems(counts: dict[str, list[int]]) -> list[str]:
    """Results on real patients describe groups large enough to hide each of them."""
    groups = {name: n for name, n in counts.items() if name.startswith("patients_")}
    if not groups:
        return ["real patients: group sizes are missing (counts named patients_*)"]
    return [
        f"real patients: {name} has fewer than {MIN_GROUP} patients"
        for name, sizes in groups.items()
        if min(sizes) < MIN_GROUP
    ]


def _metric_problems(metric: object, n_seeds: int) -> list[str]:
    if not isinstance(metric, dict) or not {"per_seed", "mean", "std"} <= metric.keys():
        return ["needs per_seed, mean and std"]
    values = metric["per_seed"]
    if len(values) != n_seeds:
        return [f"{len(values)} values for {n_seeds} seeds"]
    if not all(isinstance(v, int | float) and math.isfinite(v) for v in values):
        return ["values must be finite numbers"]
    if len(values) < 2:
        return ["no variance with a single value"]
    expected = {"mean": statistics.fmean(values), "std": statistics.stdev(values)}
    return [
        f"{field} is {metric[field]}, recomputed {truth}"
        for field, truth in expected.items()
        if not math.isclose(metric[field], truth, rel_tol=1e-9, abs_tol=1e-9)
    ]


def render_table(result: dict, pattern: str = "*") -> str:
    """Render the metrics matching ``pattern`` as a Markdown table."""
    shown = {
        name: f"{metric['mean']:.3f} ± {metric['std']:.3f}"
        for name, metric in result["metrics"].items()
    } | dict.fromkeys(result.get("not_resolvable", []), "not resolvable")
    lines = ["| Metric | Mean ± SD | Seeds |", "|---|---|---|"] + [
        f"| `{name}` | {value} | {len(result['seeds'])} |"
        for name, value in shown.items()
        if fnmatch(name, pattern)
    ]
    if counts := result.get("counts"):
        ranges = [f"{name} {min(n)}–{max(n)}" for name, n in counts.items()]
        lines += ["", f"Range over seeds: {', '.join(ranges)}."]
    return "\n".join(lines)
