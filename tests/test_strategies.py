import functools
from collections.abc import Sequence

import numpy as np
import pytest

from swarm import (
    behaviors,
    hexgrid,
    observations,
    shared,
    sim_runner,
    strategies,
    world,
    world_config,
)

GRID = hexgrid.HexGrid(20)
VIEW_RADIUS = 2

FAR_TARGET = (20, 35)


def _make_env(communication_range: int = 0) -> world.World:
    settings = world_config.WorldConfig(
        communication_range=communication_range,
        sharing_mode=shared.SharingMode.MAPS,
    )
    return world.World(settings, GRID)


def _all_strategies() -> list[strategies.BaseStrategy]:
    return [
        strategies.RandomWalk(GRID, VIEW_RADIUS),
        strategies.Spacing(GRID, VIEW_RADIUS),
        strategies.NearestUnsearched(GRID, VIEW_RADIUS),
    ]


def _place(
    sim: world.World,
    positions: list[hexgrid.AxialCoord],
    target: hexgrid.AxialCoord,
) -> observations.ObservationsArray:
    for robot, position in zip(sim.robots, positions, strict=True):
        robot.position = position
    sim.target = target
    return sim.step([hexgrid.Move.NONE] * len(positions))[0]


def _knowledge(
    position: hexgrid.AxialCoord,
    teammates: Sequence[hexgrid.AxialCoord] = (),
    headings: Sequence[hexgrid.AxialCoord] = (),
    searched: np.ndarray | None = None,
) -> observations.Knowledge:
    view = observations.blank(GRID.size)
    channels = view.to_array()
    channels[observations.Channel.SELF][position] = 1
    for teammate in teammates:
        channels[observations.Channel.TEAMMATES][teammate] = 1
    for heading in headings:
        channels[observations.Channel.HEADING][heading] = 1
    if searched is not None:
        channels[observations.Channel.SEARCHED] = searched
    return observations.Knowledge(GRID, VIEW_RADIUS, view)


@pytest.mark.parametrize("strategy", _all_strategies(), ids=lambda p: p.name)
def test_actions_are_valid(strategy: strategies.BaseStrategy) -> None:
    sim = _make_env(2)
    rng = np.random.default_rng(0)
    views = sim.start(0, num_robots=4)
    for _ in range(60):
        actions = [
            strategy.decide(views[robot], rng)
            for robot in range(sim.num_robots)
        ]
        assert all(
            isinstance(action, hexgrid.Move) or action == hexgrid.Move.NONE
            for action in actions
        )
        views, _, done, _ = sim.step(actions)
        if done:
            break


@pytest.mark.parametrize("strategy", _all_strategies(), ids=lambda p: p.name)
def test_seen_target_is_chased(strategy: strategies.BaseStrategy) -> None:
    sim = _make_env()
    sim.start(0, num_robots=2)
    views = _place(sim, [(20, 20), (10, 20)], (22, 18))
    rng = np.random.default_rng(1)
    for _ in range(20):
        action = strategy.decide(views[0], rng)
        assert action is hexgrid.Move.SOUTHEAST


@pytest.mark.parametrize("strategy", _all_strategies(), ids=lambda p: p.name)
def test_blocked_chase_takes_other_reducing_step(
    strategy: strategies.BaseStrategy,
) -> None:
    sim = _make_env()
    sim.start(0, num_robots=2)
    views = _place(sim, [(20, 20), (21, 20)], (22, 19))
    rng = np.random.default_rng(1)
    for _ in range(20):
        action = strategy.decide(views[0], rng)
        assert action is hexgrid.Move.SOUTHEAST


def test_blocked_chase_with_no_reducing_step_stays() -> None:
    sim = _make_env()
    sim.start(0, num_robots=2)
    views = _place(sim, [(20, 20), (21, 20)], (21, 20))
    rng = np.random.default_rng(1)
    action = strategies.RandomWalk(GRID, VIEW_RADIUS).decide(views[0], rng)
    assert action == hexgrid.Move.NONE


def test_nearest_unsearched_heads_to_unsearched_cell() -> None:
    sim = _make_env()
    sim.start(0, num_robots=2)
    views = _place(sim, [(20, 20), (10, 20)], FAR_TARGET)
    channels = views[0].to_array()
    channels[observations.Channel.SEARCHED] = 1
    channels[observations.Channel.SEARCHED][(25, 20)] = 0
    view = observations.Observation(channels)
    strategy = strategies.NearestUnsearched(GRID, VIEW_RADIUS)
    action = strategy.decide(view, np.random.default_rng(0))
    assert action is hexgrid.Move.EAST


def test_nearest_unsearched_skips_teammate_heading() -> None:
    strategy = strategies.NearestUnsearched(GRID, VIEW_RADIUS)
    searched = np.ones((41, 41), dtype=np.float32)
    searched[(23, 20)] = 0
    searched[(15, 20)] = 0
    rng = np.random.default_rng(0)
    knowledge = _knowledge((20, 20), headings=[(23, 20)], searched=searched)
    assert strategy._explore(knowledge, rng) is hexgrid.Move.WEST
    knowledge = _knowledge(
        (20, 20), headings=[(23, 20), (15, 20)], searched=searched
    )
    assert strategy._explore(knowledge, rng) is hexgrid.Move.EAST


def test_spacing_moves_away_from_visible_teammate() -> None:
    sim = _make_env()
    sim.start(0, num_robots=2)
    views = _place(sim, [(20, 20), (21, 20)], FAR_TARGET)
    rng = np.random.default_rng(0)
    action = strategies.Spacing(GRID, VIEW_RADIUS).decide(views[0], rng)
    assert hexgrid.distance(hexgrid.step((20, 20), action), (21, 20)) == 2


def test_spacing_does_not_freeze_at_centre_or_alone() -> None:
    sim = _make_env()
    sim.start(0, num_robots=2)
    rng = np.random.default_rng(0)
    for position in [(20, 20), (24, 17)]:
        views = _place(sim, [position, (10, 20)], FAR_TARGET)
        actions = {
            strategies.Spacing(GRID, VIEW_RADIUS).decide(views[0], rng)
            for _ in range(30)
        }
        assert hexgrid.Move.NONE not in actions
        assert len(actions) > 1


def test_spacing_never_leaves_arena() -> None:
    sim = _make_env()
    sim.start(0, num_robots=2)
    rng = np.random.default_rng(0)
    for position in [(40, 20), (40, 0), (20, 40), (0, 40), (30, 30)]:
        views = _place(sim, [position, (15, 20)], FAR_TARGET)
        action = strategies.Spacing(GRID, VIEW_RADIUS).decide(views[0], rng)
        if action != hexgrid.Move.NONE:
            assert sim.grid.is_inbounds(hexgrid.step(position, action))


def test_spacing_explore_is_none_when_alone_at_centre() -> None:
    rng = np.random.default_rng(0)
    spacing = strategies.Spacing(GRID, VIEW_RADIUS)
    assert not spacing._explore(_knowledge((20, 20), []), rng)


def test_spacing_explore_steps_inward_from_rim() -> None:
    spacing = strategies.Spacing(GRID, VIEW_RADIUS)
    move = spacing._explore(_knowledge((40, 20), []), np.random.default_rng(0))
    assert move
    assert (
        behaviors.rim_signed_distance(hexgrid.step((40, 20), move), GRID) == -1
    )


def test_spacing_explore_is_none_when_surrounded() -> None:
    rng = np.random.default_rng(0)
    spacing = strategies.Spacing(GRID, VIEW_RADIUS)
    teammates = GRID.neighbors_of((20, 20))
    assert not spacing._explore(_knowledge((20, 20), teammates), rng)


def test_run_episode_result_fields() -> None:
    settings = world_config.WorldConfig(communication_range=40)
    build_strategy = functools.partial(
        strategies.NearestUnsearched, GRID, settings.view_radius
    )
    result = sim_runner.run_episode(settings, GRID, build_strategy, seed=10_000)
    assert result.strategy == "nearest_unsearched"
    assert result.swarm.communication_range == 40
    assert settings.min_robots <= result.swarm.num_robots <= settings.max_robots
    assert result.seed == 10_000
    assert 0 < result.info.step <= 400
    assert 0 < result.info.coverage <= 1
