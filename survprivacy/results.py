"""Published results: per-seed values, their summary, and the rules they must meet.

A result is a JSON-ready dict. Standard deviations are sample standard deviations
(``ddof=1``) over seeds.
"""

import math
import statistics

MIN_SEEDS = 5


def build_result(
    name: str, seeds: list[int], values: dict[str, list[float]], config: dict
) -> dict:
    """Summarise per-seed metric values, refusing anything that is not publishable."""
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
    return problems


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


def render_table(result: dict) -> str:
    """Render a result as the Markdown table used in the documentation."""
    rows = [
        f"| `{name}` | {m['mean']:.3f} ± {m['std']:.3f} | {len(result['seeds'])} |"
        for name, m in result["metrics"].items()
    ]
    return "\n".join(["| Metric | Mean ± SD | Seeds |", "|---|---|---|", *rows])
