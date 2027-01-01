"""TPR against FPR on log scales, where the exposed patients are visible."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from survprivacy.experiments.common import STATUSES
from survprivacy.figures import save_with_sources

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
_FLOOR = 5e-4


def draw_roc_panels(
    sources: list[Path],
    path: Path,
    lines: dict[str, tuple[str, str]],
    *,
    note: Callable[[dict], str],
    decorate: Callable | None = None,
    title: Callable[[dict], str] | None = None,
) -> None:
    """One column per result file, one row per status.

    ``lines`` maps a curve name to its label and colour, ``note`` describes the setup from
    the configuration, ``decorate(axis, result, status)`` adds marks to a panel,
    and ``title(config)`` names a column.
    """
    results = [json.loads(source.read_text("utf-8")) for source in sources]
    figure = Figure(figsize=(3.1 * len(results) + 0.6, 6.6), layout="constrained")
    axes = figure.subplots(2, len(results), sharex=True, sharey=True, squeeze=False)
    for column, result in enumerate(results):
        for row, status in enumerate(STATUSES):
            axis = axes[row][column]
            _draw_panel(axis, result, status, lines)
            if decorate:
                decorate(axis, result, status)
        config = result["config"]
        axes[0][column].set_title(
            title(config)
            if title
            else f"{config['n_genes']} genes, {config['censoring']:.0%} censored",
            fontsize=10,
            color=INK,
        )
        axes[1][column].set_xlabel("False positive rate", color=INK)
    for row, status in enumerate(STATUSES):
        label = f"{status.capitalize()}\nTrue positive rate"
        axes[row][0].set_ylabel(label, color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="outside upper center", ncols=3, frameon=False, fontsize=9
    )
    figure.supxlabel(
        f"{note(results[0]['config'])}, {len(results[0]['seeds'])} seeds. "
        "Lines: mean; bands: ±1 SD; dashed: chance.",
        fontsize=8,
        color=MUTED,
    )
    save_with_sources(figure, path, sources)


def _draw_panel(axis, result: dict, status: str, lines: dict) -> None:
    grid = np.array(result["fpr_grid"])
    axis.plot([_FLOOR, 1], [_FLOOR, 1], color=MUTED, lw=1, ls=(0, (3, 3)))
    for name, (label, color) in lines.items():
        curve = np.array(result["curves"][f"{name}_{status}"], dtype=float)
        mean, spread = curve.mean(axis=0), curve.std(axis=0, ddof=1)
        visible = np.where(mean > _FLOOR, mean, np.nan)
        axis.plot(grid, visible, color=color, lw=2, label=label)
        low = np.clip(mean - spread, _FLOOR, 1)
        high = np.clip(mean + spread, _FLOOR, 1)
        axis.fill_between(grid, low, high, color=color, alpha=0.15, lw=0)
    axis.set(xscale="log", yscale="log", xlim=(1e-3, 1), ylim=(_FLOOR, 1.15))
    axis.grid(color=GRID, lw=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=8, which="both")
