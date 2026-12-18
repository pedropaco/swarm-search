"""Charts and summary tables for the results notebook."""

import itertools
import pathlib
from collections.abc import Sequence
from typing import cast

import numpy as np
import pandas as pd
from matplotlib import axes, figure
from matplotlib import pyplot as plt

from swarm import dqn, shared, strategies, world_config

COMM_RANGES = shared.COMM_RANGES
STEP_LIMIT = world_config.WorldConfig().step_limit
RANGE_LABELS: dict[int, str] = {0: "0\nno sharing", 40: "40\nfull sharing"}
LINE_STRATEGIES: dict[str, str] = {
    strategies.NearestUnsearched.name: "Nearest unsearched",
    dqn.DQNPolicy.name: "DQN",
}
FLAT_STRATEGIES: dict[str, str] = {
    strategies.RandomWalk.name: "Random walk",
    strategies.Spacing.name: "Spacing rule",
}
FLAT_COLORS: dict[str, str] = {
    strategies.RandomWalk.name: "tab:purple",
    strategies.Spacing.name: "grey",
}
MODE_LABELS: dict[shared.SharingMode, str] = {
    shared.SharingMode.MAPS: "maps shared",
    shared.SharingMode.INTENT: "headings shared",
}
MODE_STYLES: dict[shared.SharingMode, str] = {
    shared.SharingMode.MAPS: "-",
    shared.SharingMode.INTENT: "--",
}
SERIES_OFFSET = 0.06
VISUALIZATIONS = pathlib.Path("visualizations")


def _positions(ranges: Sequence[int]) -> dict[int, int]:
    return {value: index for index, value in enumerate(ranges)}


def _axis_ranges(axis: axes.Axes, ranges: Sequence[int]) -> None:
    positions = _positions(ranges)
    axis.set_xticks([float(value) for value in positions.values()])
    axis.set_xticklabels(
        [RANGE_LABELS.get(value, str(value)) for value in ranges]
    )
    axis.set_xlabel("Communication range (hex cells)")


def _series(
    frame: pd.DataFrame, strategy: str, mode: str, column: str
) -> pd.DataFrame:
    rows = cast(
        pd.DataFrame,
        frame[
            (frame["strategy"] == strategy) & (frame["sharing_mode"] == mode)
        ],
    )
    grouped = rows.groupby("communication_range")[column]
    return pd.DataFrame(
        {
            "mean": grouped.mean(),
            "std": grouped.std(ddof=1),
            "count": grouped.size(),
        }
    )


def _confidence_95(stats: pd.DataFrame) -> pd.Series:
    return cast(pd.Series, 1.96 * stats["std"] / np.sqrt(stats["count"]))


def _plot_lines(
    axis: axes.Axes,
    frame: pd.DataFrame,
    column: str,
    ranges: Sequence[int],
    scale: float,
) -> None:
    positions = _positions(ranges)
    series = itertools.product(LINE_STRATEGIES.items(), MODE_STYLES.items())
    for index, ((strategy, label), (mode, style)) in enumerate(series):
        stats = _series(frame, strategy, mode, column)
        stats = cast(pd.DataFrame, stats[stats.index.isin(list(ranges))])
        if stats.empty:
            continue
        shift = (index - 1.5) * SERIES_OFFSET
        x = [positions[int(value)] + shift for value in stats.index]
        axis.errorbar(
            x,
            stats["mean"] * scale,
            yerr=_confidence_95(stats) * scale,
            fmt=f"o{style}",
            capsize=3,
            label=f"{label}, {MODE_LABELS[mode]}",
        )
    for strategy, label in FLAT_STRATEGIES.items():
        values = cast(pd.Series, frame[frame["strategy"] == strategy][column])
        if values.empty:
            continue
        axis.axhline(
            float(values.mean()) * scale,
            color=FLAT_COLORS[strategy],
            linestyle=":",
            label=label,
        )
    _axis_ranges(axis, ranges)


def _target_rows(frame: pd.DataFrame, target_mode: str) -> pd.DataFrame:
    rows = cast(pd.DataFrame, frame[frame["target_mode"] == target_mode])
    rows = rows.copy()
    rows["caught"] = rows["caught"].astype(bool)
    return rows


def headline(
    frame: pd.DataFrame,
    target_mode: str = shared.TargetMode.STATIC,
    ranges: Sequence[int] = COMM_RANGES,
) -> figure.Figure:
    """Plot search performance against communication range.

    Args:
        frame: Episode results from run_matrix.
        target_mode: Target behavior used.
        ranges: The communication ranges to show, in plot order.

    Returns:
        A two-panel figure, steps to catch beside percentage caught.
        Error bars are 95% confidence intervals of the mean.
    """
    rows = _target_rows(frame, target_mode)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    _plot_lines(left, rows, "steps", ranges, 1.0)
    left.set_ylabel(f"Steps to catch (misses count as {STEP_LIMIT})")
    _plot_lines(right, rows, "caught", ranges, 100.0)
    right.set_ylabel(f"Episodes caught within {STEP_LIMIT} steps (%)")
    right.set_ylim(top=101)
    title = (
        "Static target"
        if target_mode == shared.TargetMode.STATIC
        else "Moving target"
    )
    fig.suptitle(f"{title}: search performance against communication range")
    handles, labels = right.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize="small",
        bbox_to_anchor=(0.5, -0.08),
    )
    fig.tight_layout()
    return fig


CURVE_RANGES: tuple[int, ...] = (0, 2, 40)


def _catch_curve(subset: pd.DataFrame) -> tuple[list[float], list[float]]:
    steps = subset["steps"].to_numpy(dtype=float)
    caught = subset["caught"].to_numpy(dtype=bool)
    finished = np.sort(steps[caught])
    total = len(steps)
    x = [0.0, *finished, float(STEP_LIMIT)]
    y = [0.0, *(np.arange(1, len(finished) + 1) * 100.0 / total)]
    y.append(y[-1])
    return x, y


def _plot_curves(
    axis: axes.Axes,
    rows: pd.DataFrame,
    communication_range: int,
    sharing_mode: str,
) -> None:
    for strategy, label in LINE_STRATEGIES.items():
        subset = cast(
            pd.DataFrame,
            rows[
                (rows["strategy"] == strategy)
                & (rows["sharing_mode"] == sharing_mode)
                & (rows["communication_range"] == communication_range)
            ],
        )
        if subset.empty:
            continue
        x, y = _catch_curve(subset)
        axis.step(x, y, where="post", label=label)
    for strategy, label in FLAT_STRATEGIES.items():
        subset = cast(pd.DataFrame, rows[rows["strategy"] == strategy])
        if subset.empty:
            continue
        x, y = _catch_curve(subset)
        axis.step(
            x,
            y,
            where="post",
            color=FLAT_COLORS[strategy],
            linestyle=":",
            label=label,
        )
    axis.set_xlim(0, STEP_LIMIT)
    axis.set_ylim(0, 101)
    axis.set_xlabel("Steps")
    label = RANGE_LABELS.get(communication_range, str(communication_range))
    axis.set_title(f"range {label}".replace("\n", ", "))
    axis.grid(True, alpha=0.3)


def catch_curves(
    frame: pd.DataFrame,
    target_mode: str = shared.TargetMode.STATIC,
    sharing_mode: str = shared.SharingMode.MAPS,
    ranges: Sequence[int] = CURVE_RANGES,
) -> figure.Figure:
    rows = _target_rows(frame, target_mode)
    fig, panels = plt.subplots(
        1, len(ranges), figsize=(4.2 * len(ranges), 4), sharey=True
    )
    for axis, communication_range in zip(panels, ranges, strict=True):
        _plot_curves(axis, rows, communication_range, sharing_mode)
    panels[0].set_ylabel("Target caught by this step (% of episodes)")
    title = (
        "Static target"
        if target_mode == shared.TargetMode.STATIC
        else "Moving target"
    )
    fig.suptitle(
        f"{title}, {MODE_LABELS[shared.SharingMode(sharing_mode)]}: "
        "cumulative catches against steps"
    )
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize="small",
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.tight_layout()
    return fig


def results_table(
    frame: pd.DataFrame, target_mode: str = shared.TargetMode.STATIC
) -> pd.DataFrame:
    """Summarise episode results per strategy.

    Args:
        frame: Episode results from run_matrix, one row per episode.
        target_mode: Which target behavior to keep.

    Returns:
        A display table, its steps preformatted as a "mean ± sd"
        string beside catch percentage and episode count.
    """
    rows = _target_rows(frame, target_mode)
    grouped = rows.groupby(
        ["strategy", "sharing_mode", "communication_range"], sort=True
    )
    table = grouped.agg(
        steps_mean=("steps", "mean"),
        steps_std=("steps", lambda values: values.std(ddof=1)),
        catch_rate=("caught", "mean"),
        n=("seed", "size"),
    ).reset_index()
    table["steps"] = [
        f"{mean:.1f} ± {std:.1f}"
        for mean, std in zip(table["steps_mean"], table["steps_std"])
    ]
    table["caught (%)"] = (table["catch_rate"] * 100).round(1)
    columns = {
        "strategy": "Strategy",
        "sharing_mode": "Sharing mode",
        "communication_range": "Communication range",
        "steps": "Steps",
        "caught (%)": "Caught (%)",
        "n": "Episodes",
    }
    return cast(pd.DataFrame, table[list(columns)].rename(columns=columns))


def learning_curve(log: pd.DataFrame, window: int = 50) -> figure.Figure:
    """Plot how a DQN run's catch rate and episode length changed.

    Args:
        log: A train_dqn log.csv, one row per training episode.
        window: Episodes per rolling mean.

    Returns:
        A figure with both curves on twin axes, split and labeled at
        each curriculum stage change.
    """
    caught = log["caught"].astype(bool).rolling(window).mean()
    steps = log["steps"].rolling(window).mean()
    fig, left = plt.subplots(figsize=(9, 4.5))
    right = left.twinx()
    left.plot(log["episode"], caught, color="tab:blue")
    right.plot(log["episode"], steps, color="tab:orange")
    left.set_ylim(0, 1.05)
    left.set_xlabel("Training episode")
    left.set_ylabel(f"Catch rate, {window}-episode window", color="tab:blue")
    right.set_ylabel(
        f"Steps per episode, {window}-episode window", color="tab:orange"
    )
    _shade_stages(left, log)
    fig.suptitle("DQN learning curve")
    fig.tight_layout()
    return fig


_LABEL_HEIGHTS = (1.0, 1.07)


def _shade_stages(axis: axes.Axes, log: pd.DataFrame) -> None:
    # A stage caps target spawn distance from the nearest robot; 0 is uncapped.
    stage = log["max_target_distance"].fillna(0).astype(int)
    changed = stage.ne(stage.shift()).to_numpy()
    boundaries = cast(pd.Series, log["episode"][changed])
    for episode in boundaries.to_numpy()[1:]:
        axis.axvline(float(episode), color="grey", linestyle=":", linewidth=1)
    starts = np.append(boundaries.to_numpy(), log["episode"].max() + 1)
    labels = stage.loc[boundaries.index].to_numpy()
    for index, (start, end, label) in enumerate(
        zip(starts[:-1], starts[1:], labels)
    ):
        text = "free" if label == 0 else f"≤{label}"
        axis.text(
            (start + end) / 2,
            _LABEL_HEIGHTS[index % len(_LABEL_HEIGHTS)],
            text,
            ha="center",
            va="bottom",
            fontsize="small",
            color="grey",
        )


def save(fig: figure.Figure, name: str) -> pathlib.Path:
    """Write a figure into the visualizations directory.

    Returns:
        The path written.
    """
    VISUALIZATIONS.mkdir(exist_ok=True)
    path = VISUALIZATIONS / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    return path
