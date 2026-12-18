"""Handles rendering of the simulation with Matplotlib."""

import dataclasses
import math
import pathlib
from collections.abc import Sequence
from typing import cast

import numpy as np
from matplotlib import (
    animation,
    artist,
    axes,
    collections,
    figure,
    patches,
    pyplot,
)

from swarm import hexgrid, shared, sim_runner, world, world_config

_HEX_SIZE = 1.0
_SQRT3 = math.sqrt(3)
_VIEW_CIRCLE_RADIUS = 2.6
_AXES_MARGIN = 3.0
_LAST_FRAME_MS = 3_000

_ROBOT_COLORS = (
    "tab:blue",
    "tab:orange",
    "tab:green",
    "tab:red",
    "tab:purple",
    "tab:brown",
    "tab:pink",
    "tab:gray",
)
_SEARCHED_COLOR = "lightblue"
_UNSEARCHED_COLOR = "whitesmoke"
_EDGE_COLOR = "silver"
_TARGET_COLOR = "dimgray"
_CATCH_COLOR = "gold"


@dataclasses.dataclass
class Frame:
    grid: hexgrid.HexGrid
    positions: tuple[hexgrid.AxialCoord, ...]
    target: hexgrid.AxialCoord
    team_map: np.ndarray
    maps: np.ndarray
    known_target: tuple[hexgrid.AxialCoord | None, ...]
    caught: bool
    step: int


def capture(sim: world.World) -> Frame:
    """Freeze what the world looks like right now."""
    return Frame(
        grid=sim.grid,
        positions=tuple(robot.position for robot in sim.robots),
        target=sim.target,
        team_map=sim.team_map.copy(),
        maps=np.stack([robot.searched for robot in sim.robots]),
        known_target=tuple(robot.target_located_at for robot in sim.robots),
        caught=sim.caught,
        step=sim.step_count,
    )


def record_episode(
    config: world_config.WorldConfig,
    grid: hexgrid.HexGrid,
    build_strategy: shared.StrategyFactory,
    seed: int,
    num_robots: int | None = None,
) -> list[Frame]:
    """Run one episode, keeping a frame per step."""
    frames: list[Frame] = []
    sim_runner.run_episode(
        config,
        grid,
        build_strategy,
        seed,
        num_robots,
        on_step=lambda sim: frames.append(capture(sim)),
    )
    return frames


def _cell_to_screen(cell: hexgrid.AxialCoord) -> tuple[float, float]:
    return (_SQRT3 * (cell[0] + cell[1] / 2), -1.5 * cell[1])


def _hex_corners(center: tuple[float, float]) -> np.ndarray:
    corners = []
    for corner_index in range(6):
        angle = math.radians(60 * corner_index - 30)
        corners.append(
            (
                center[0] + _HEX_SIZE * math.cos(angle),
                center[1] + _HEX_SIZE * math.sin(angle),
            )
        )
    return np.array(corners)


def _sample(frames: Sequence[Frame], stride: int) -> list[Frame]:
    sampled = list(frames[::stride])
    if frames and sampled[-1] is not frames[-1]:
        sampled.append(frames[-1])
    return sampled


class _Scene:
    def __init__(
        self,
        ax: axes.Axes,
        grid: hexgrid.HexGrid,
        num_robots: int,
    ) -> None:
        self.cells = grid.cells
        self.grid = collections.PolyCollection(
            [_hex_corners(_cell_to_screen(cell)) for cell in grid.cells],
            facecolors=_UNSEARCHED_COLOR,
            edgecolors=_EDGE_COLOR,
            linewidths=0.3,
        )
        ax.add_collection(self.grid)
        colors = [
            _ROBOT_COLORS[index % len(_ROBOT_COLORS)]
            for index in range(num_robots)
        ]
        self.robots = ax.scatter(
            [],
            [],
            s=40,
            zorder=3,
            edgecolors="black",
            linewidths=0.5,
        )
        if colors:
            self.robots.set_facecolor(colors)
        self.views = [
            patches.Circle(
                (0, 0),
                _VIEW_CIRCLE_RADIUS,
                fill=False,
                edgecolor=color,
                linewidth=1.0,
                alpha=0.8,
            )
            for color in colors
        ]
        for view in self.views:
            ax.add_patch(view)
        self.target_marker = ax.scatter(
            [], [], marker="x", s=60, c=_TARGET_COLOR, alpha=0.4, zorder=4
        )
        self.catch_marker = ax.scatter(
            [], [], marker="*", s=300, c=_CATCH_COLOR, zorder=5
        )
        self.step_text = ax.text(
            0.02, 0.98, "", transform=ax.transAxes, va="top"
        )
        screen_points = [_cell_to_screen(cell) for cell in grid.cells]
        xs = [point[0] for point in screen_points]
        ys = [point[1] for point in screen_points]
        ax.set_xlim(min(xs) - _AXES_MARGIN, max(xs) + _AXES_MARGIN)
        ax.set_ylim(min(ys) - _AXES_MARGIN, max(ys) + _AXES_MARGIN)
        ax.set_aspect("equal")
        ax.set_axis_off()

    def update(
        self, frame: Frame, robot_index: int | None
    ) -> tuple[artist.Artist, ...]:
        shading = (
            frame.maps[robot_index]
            if robot_index is not None
            else frame.team_map
        )
        self.grid.set_facecolor(
            [
                _SEARCHED_COLOR if shading[cell_index] else _UNSEARCHED_COLOR
                for cell_index in self.cells
            ]
        )
        positions = [_cell_to_screen(cell) for cell in frame.positions]
        if positions:
            self.robots.set_offsets(positions)
        else:
            self.robots.set_offsets(np.empty((0, 2)))
        for view, (screen_x, screen_y) in zip(self.views, positions):
            view.center = (screen_x, screen_y)
        target_xy = _cell_to_screen(frame.target)
        if frame.caught:
            self.target_marker.set_offsets(np.empty((0, 2)))
            self.catch_marker.set_offsets([target_xy])
        else:
            self.target_marker.set_offsets([target_xy])
            self.catch_marker.set_offsets(np.empty((0, 2)))
        self.step_text.set_text(f"step {frame.step}")
        return (
            self.grid,
            self.robots,
            self.target_marker,
            self.catch_marker,
            self.step_text,
            *self.views,
        )


def render_frame(
    frame_or_env: Frame | world.World,
    ax: axes.Axes | None = None,
    robot_index: int | None = None,
) -> figure.Figure:
    """Draw one frame, or a live world, on an axis."""
    frame = (
        capture(frame_or_env)
        if isinstance(frame_or_env, world.World)
        else frame_or_env
    )
    if not ax:
        _, ax = pyplot.subplots(figsize=(6, 6))
    scene = _Scene(ax, frame.grid, len(frame.positions))
    scene.update(frame, robot_index)
    return cast(figure.Figure, ax.figure)


def animate_episode(
    frames: Sequence[Frame],
    stride: int = 1,
    interval_ms: int = 100,
    title: str = "",
    robot_index: int | None = None,
) -> animation.FuncAnimation:
    """Play recorded frames as one animation."""
    sampled = _sample(frames, stride)
    figure_object, ax = pyplot.subplots(figsize=(6, 6))
    if title:
        ax.set_title(title)
    scene = _Scene(ax, sampled[0].grid, len(sampled[0].positions))

    def _update(frame_index: int) -> tuple[artist.Artist, ...]:
        return scene.update(sampled[frame_index], robot_index)

    return animation.FuncAnimation(
        figure_object,
        _update,
        frames=len(sampled),
        interval=interval_ms,
        blit=False,
    )


class _HoldLastFrameWriter(animation.PillowWriter):
    def finish(self) -> None:
        frames = self._frames  # pyright: ignore[reportAttributeAccessIssue]
        durations = [int(1000 / self.fps)] * (len(frames) - 1)
        durations.append(_LAST_FRAME_MS)
        frames[0].save(
            self.outfile,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
        )


def save_gif(
    anim: animation.FuncAnimation,
    path: pathlib.Path,
    fps: int = 10,
    dpi: int = 72,
) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(path), writer=_HoldLastFrameWriter(fps=fps), dpi=dpi)
    return path


def side_by_side(
    frame_lists: Sequence[Sequence[Frame]],
    titles: Sequence[str],
    stride: int = 1,
    interval_ms: int = 100,
    robot_index: int | None = None,
) -> animation.FuncAnimation:
    """Play several episodes together, one panel each."""
    sampled_lists = [_sample(frames, stride) for frames in frame_lists]
    max_length = max(len(sampled) for sampled in sampled_lists)
    for sampled in sampled_lists:
        while len(sampled) < max_length:
            sampled.append(sampled[-1])
    figure_object, raw_axes = pyplot.subplots(
        1, len(sampled_lists), figsize=(6 * len(sampled_lists), 6)
    )
    axes_list = [raw_axes] if len(sampled_lists) == 1 else list(raw_axes)
    scenes = []
    for ax, title, sampled in zip(axes_list, titles, sampled_lists):
        if title:
            ax.set_title(title)
        scenes.append(_Scene(ax, sampled[0].grid, len(sampled[0].positions)))

    def _update(frame_index: int) -> tuple[artist.Artist, ...]:
        artists = []
        for scene, sampled in zip(scenes, sampled_lists):
            artists.extend(scene.update(sampled[frame_index], robot_index))
        return tuple(artists)

    return animation.FuncAnimation(
        figure_object,
        _update,
        frames=max_length,
        interval=interval_ms,
        blit=False,
    )
