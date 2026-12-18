import numpy as np
import pytest

from swarm import (
    hexgrid,
    observations,
    shared,
    world,
    world_config,
)

GRID = hexgrid.HexGrid(20)
MOVES = tuple(hexgrid.Move)


def _random_action(rng: np.random.Generator) -> hexgrid.Move:
    return MOVES[int(rng.integers(len(MOVES)))]


def _make_env(
    communication_range: int,
    sharing_mode: shared.SharingMode = shared.SharingMode.MAPS,
    step_limit: int = 400,
) -> world.World:
    settings = world_config.WorldConfig(
        communication_range=communication_range,
        sharing_mode=sharing_mode,
        step_limit=step_limit,
    )
    return world.World(settings, GRID)


def _place(
    swarm: world.World,
    positions: list[hexgrid.AxialCoord],
    target: hexgrid.AxialCoord,
) -> None:
    for robot, position in zip(swarm.robots, positions, strict=True):
        robot.position = position
    swarm.target = target


def _run_random(
    swarm: world.World, seed: int, steps: int
) -> list[observations.ObservationsArray]:
    rng = np.random.default_rng(seed)
    swarm.start(seed, num_robots=4)
    trace = []
    for _ in range(steps):
        actions = [_random_action(rng) for _ in range(swarm.num_robots)]
        observation, _, done, _ = swarm.step(actions)
        trace.append(observation)
        if done:
            break
    return trace


def test_same_seed_same_episode() -> None:
    first = _make_env(2)
    second = _make_env(2)
    first_trace = _run_random(first, 7, 50)
    second_trace = _run_random(second, 7, 50)
    assert [robot.position for robot in first.robots] == [
        robot.position for robot in second.robots
    ]
    assert first.target == second.target
    assert len(first_trace) == len(second_trace)
    for left, right in zip(first_trace, second_trace):
        for mine, theirs in zip(left, right):
            assert np.array_equal(mine.to_array(), theirs.to_array())


def test_arena_has_1261_cells() -> None:
    assert len(GRID.cells) == 1261
    assert np.count_nonzero(~GRID.off_grid_mask) == 1261


def test_interior_cell_has_six_neighbours_at_distance_one() -> None:
    cell = (23, 15)
    neighbours = GRID.neighbors_of(cell)
    assert len(neighbours) == 6
    assert len(set(neighbours)) == 6
    for neighbour in neighbours:
        assert hexgrid.distance(cell, neighbour) == 1


def test_distance_is_symmetric() -> None:
    rng = np.random.default_rng(0)
    cells = GRID.cells
    for _ in range(200):
        a = cells[rng.integers(len(cells))]
        b = cells[rng.integers(len(cells))]
        assert hexgrid.distance(a, b) == hexgrid.distance(b, a)


def test_radius_two_covers_19_cells() -> None:
    assert len(GRID.cells_within_reach_of((24, 22), 2)) == 19


def test_robots_stay_in_arena_and_apart() -> None:
    swarm = _make_env(0)
    rng = np.random.default_rng(3)
    swarm.start(3, num_robots=6)
    for _ in range(400):
        actions = [_random_action(rng) for _ in range(swarm.num_robots)]
        _, _, done, _ = swarm.step(actions)
        positions = [robot.position for robot in swarm.robots]
        for position in positions:
            assert swarm.grid.is_inbounds(position)
        assert len(set(positions)) == swarm.num_robots
        if done:
            break


def test_blocked_move_stays_in_place() -> None:
    swarm = _make_env(0)
    swarm.start(0, num_robots=2)
    _place(swarm, [(20, 20), (21, 20)], (20, 35))
    swarm.step([hexgrid.Move.EAST, hexgrid.Move.NONE])
    assert [robot.position for robot in swarm.robots] == [(20, 20), (21, 20)]
    assert swarm.robots[0].came_from == (20, 20)
    assert not swarm.robots[0].heading


@pytest.mark.parametrize(
    ("action", "destination", "heading"),
    [
        (hexgrid.Move.NONE, (20, 20), None),
        (hexgrid.Move.EAST, (21, 20), (22, 20)),
        (hexgrid.Move.WEST, (19, 20), (18, 20)),
        (hexgrid.Move.NORTHEAST, (20, 21), (20, 22)),
        (hexgrid.Move.SOUTHWEST, (20, 19), (20, 18)),
        (hexgrid.Move.SOUTHEAST, (21, 19), (22, 18)),
        (hexgrid.Move.NORTHWEST, (19, 21), (18, 22)),
    ],
)
def test_enum_action_moves_robot(
    action: hexgrid.AxialCoord,
    destination: hexgrid.AxialCoord,
    heading: hexgrid.AxialCoord | None,
) -> None:
    swarm = _make_env(0)
    swarm.start(0, num_robots=2)
    _place(swarm, [(20, 20), (10, 20)], (20, 35))
    swarm.step([action, hexgrid.Move.NONE])
    assert [robot.position for robot in swarm.robots] == [destination, (10, 20)]
    assert swarm.robots[0].came_from == (20, 20)
    assert swarm.robots[0].heading == heading


def test_edge_move_stays_in_place() -> None:
    swarm = _make_env(0)
    swarm.start(0, num_robots=2)
    _place(swarm, [(40, 20), (10, 20)], (20, 35))
    swarm.step([hexgrid.Move.EAST, hexgrid.Move.NONE])
    assert swarm.robots[0].position == (40, 20)


def test_target_channel_is_a_field_peaking_at_the_target() -> None:
    swarm = _make_env(0)
    swarm.start(0, num_robots=2)
    _place(swarm, [(20, 20), (10, 20)], (20, 22))
    observation, _, _, _ = swarm.step([hexgrid.Move.NONE, hexgrid.Move.NONE])
    field = observation[0].channel(observations.Channel.TARGET)
    assert field[(20, 22)] == 3
    assert field[(20, 21)] == 2
    assert field[(20, 20)] == 1
    assert field[(20, 19)] == 0
    assert np.all(field[GRID.off_grid_mask] == 0)
    assert np.count_nonzero(field) == 19
    knowledge = observations.Knowledge(GRID, 2, observation[0])
    assert knowledge.known_target == (20, 22)


def test_unknown_target_leaves_the_channel_empty() -> None:
    swarm = _make_env(0)
    swarm.start(0, num_robots=2)
    _place(swarm, [(20, 20), (10, 20)], (20, 35))
    observation, _, _, _ = swarm.step([hexgrid.Move.NONE, hexgrid.Move.NONE])
    assert not observation[0].channel(observations.Channel.TARGET).any()
    knowledge = observations.Knowledge(GRID, 2, observation[0])
    assert not knowledge.known_target


def _sighted_swarm() -> world.World:
    swarm = _make_env(0)
    swarm.start(0, num_robots=2)
    _place(swarm, [(20, 20), (10, 20)], (20, 22))
    swarm.step([hexgrid.Move.NONE, hexgrid.Move.NONE])
    return swarm


def test_target_in_view_is_seen_then_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(world, "_TERRITORY_BOOST", 1.0)
    swarm = _make_env(0)
    config = swarm.config
    swarm.start(0, num_robots=2)
    _place(swarm, [(20, 20), (10, 20)], (20, 22))
    observation, rewards, done, info = swarm.step(
        [hexgrid.Move.NONE, hexgrid.Move.NONE]
    )
    assert observation[0].channel(observations.Channel.TARGET)[(20, 22)] == 3
    assert not done
    assert not info.caught
    first_step = 19 * config.coverage_reward - config.idle_penalty
    assert rewards[0] == pytest.approx(config.sighting_reward + first_step)
    assert rewards[1] == pytest.approx(first_step)
    _, rewards, _, _ = swarm.step([hexgrid.Move.NORTHEAST, hexgrid.Move.NONE])
    assert not swarm.caught
    expected = config.closing_reward + 5 * config.coverage_reward
    assert rewards[0] == pytest.approx(expected)
    assert rewards[1] == pytest.approx(-config.idle_penalty)
    _, rewards, done, info = swarm.step(
        [hexgrid.Move.NORTHEAST, hexgrid.Move.NONE]
    )
    assert done
    assert info.caught
    assert swarm.robots[0].position == (20, 22)
    assert rewards[0] == pytest.approx(config.catch_reward + expected)
    assert rewards[1] == pytest.approx(-config.idle_penalty)


def test_moving_away_from_a_known_target_is_penalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(world, "_TERRITORY_BOOST", 1.0)
    swarm = _sighted_swarm()
    config = swarm.config
    _, rewards, _, _ = swarm.step([hexgrid.Move.SOUTHWEST, hexgrid.Move.NONE])
    expected = -config.closing_reward + 5 * config.coverage_reward
    assert rewards[0] == pytest.approx(expected)
    assert rewards[1] == pytest.approx(-config.idle_penalty)


def test_stalling_in_view_of_the_target_is_penalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(world, "_TERRITORY_BOOST", 1.0)
    swarm = _sighted_swarm()
    config = swarm.config
    _, rewards, _, _ = swarm.step([hexgrid.Move.NONE, hexgrid.Move.NONE])
    expected = -config.stall_penalty - config.idle_penalty
    assert rewards[0] == pytest.approx(expected)
    assert rewards[1] == pytest.approx(-config.idle_penalty)
    _, rewards, _, _ = swarm.step([hexgrid.Move.EAST, hexgrid.Move.NONE])
    assert hexgrid.distance((21, 20), (20, 22)) == 2
    expected = -config.stall_penalty + 5 * config.coverage_reward
    assert rewards[0] == pytest.approx(expected)


def test_new_cells_pay_the_coverage_reward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(world, "_TERRITORY_BOOST", 1.0)
    swarm = _make_env(0)
    swarm.start(0, num_robots=2)
    _place(swarm, [(20, 20), (10, 20)], (30, 30))
    config = swarm.config
    _, rewards, _, _ = swarm.step([hexgrid.Move.NONE, hexgrid.Move.NONE])
    expected = 19 * config.coverage_reward - config.idle_penalty
    assert rewards[0] == pytest.approx(expected)
    _, rewards, _, _ = swarm.step([hexgrid.Move.NONE, hexgrid.Move.NONE])
    assert rewards[0] == pytest.approx(-config.idle_penalty)


def test_ending_a_step_in_place_is_penalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(world, "_TERRITORY_BOOST", 1.0)
    swarm = _make_env(0)
    config = swarm.config
    swarm.start(0, num_robots=2)
    _place(swarm, [(20, 20), (21, 20)], (20, 35))
    swarm.step([hexgrid.Move.NONE, hexgrid.Move.NONE])
    _, rewards, _, _ = swarm.step([hexgrid.Move.EAST, hexgrid.Move.NONE])
    assert swarm.robots[0].position == (20, 20)
    assert rewards[0] == pytest.approx(-config.idle_penalty)
    _, rewards, _, _ = swarm.step([hexgrid.Move.WEST, hexgrid.Move.NONE])
    assert swarm.robots[0].position == (19, 20)
    assert rewards[0] == pytest.approx(5 * config.coverage_reward)


def test_range_zero_maps_never_merge() -> None:
    swarm = _make_env(0)
    rng = np.random.default_rng(5)
    swarm.start(5, num_robots=4)
    expected = [np.zeros_like(robot.searched) for robot in swarm.robots]
    for index, robot in enumerate(swarm.robots):
        for cell in swarm.grid.cells_within_reach_of(robot.position, 2):
            expected[index][cell] = True
    for _ in range(100):
        actions = [_random_action(rng) for _ in range(swarm.num_robots)]
        _, _, done, _ = swarm.step(actions)
        for index, robot in enumerate(swarm.robots):
            for cell in swarm.grid.cells_within_reach_of(robot.position, 2):
                expected[index][cell] = True
            assert np.array_equal(robot.searched, expected[index])
        if done:
            break


def test_range_two_merges_maps_on_contact() -> None:
    swarm = _make_env(2)
    swarm.start(1, num_robots=2)
    _place(swarm, [(20, 20), (22, 20)], (20, 35))
    swarm.step([hexgrid.Move.NONE, hexgrid.Move.NONE])
    assert np.array_equal(swarm.robots[0].searched, swarm.robots[1].searched)
    assert swarm.robots[0].searched[(24, 20)]


def test_relaying_through_a_chain() -> None:
    swarm = _make_env(2)
    swarm.start(1, num_robots=3)
    _place(swarm, [(20, 20), (22, 20), (24, 20)], (20, 35))
    assert hexgrid.distance((20, 20), (24, 20)) > 2
    observation, _, _, _ = swarm.step(
        [hexgrid.Move.NONE, hexgrid.Move.NONE, hexgrid.Move.NONE]
    )
    assert np.array_equal(swarm.robots[0].searched, swarm.robots[1].searched)
    assert np.array_equal(swarm.robots[1].searched, swarm.robots[2].searched)
    assert swarm.robots[0].searched[(26, 20)]
    assert observation[0].channel(observations.Channel.TEAMMATES)[(24, 20)] == 1


def test_split_keeps_cells_and_drops_position() -> None:
    swarm = _make_env(2)
    swarm.start(1, num_robots=3)
    _place(swarm, [(20, 20), (22, 20), (24, 20)], (20, 35))
    swarm.step([hexgrid.Move.NONE, hexgrid.Move.NONE, hexgrid.Move.NONE])
    _place(swarm, [(20, 20), (22, 20), (10, 26)], (20, 35))
    observation, _, _, _ = swarm.step(
        [hexgrid.Move.NONE, hexgrid.Move.NONE, hexgrid.Move.NONE]
    )
    assert swarm.robots[0].searched[(26, 20)]
    assert observation[0].channel(observations.Channel.TEAMMATES)[(22, 20)] == 1
    assert observation[0].channel(observations.Channel.TEAMMATES)[(10, 26)] == 0
    assert not swarm.robots[0].searched[(8, 26)]


def test_full_range_maps_always_equal() -> None:
    swarm = _make_env(40)
    rng = np.random.default_rng(9)
    swarm.start(9, num_robots=4)
    for _ in range(100):
        actions = [_random_action(rng) for _ in range(swarm.num_robots)]
        _, _, done, _ = swarm.step(actions)
        for index in range(swarm.num_robots):
            assert np.array_equal(swarm.robots[index].searched, swarm.team_map)
        if done:
            break


def test_intent_mode_shares_positions_but_not_maps() -> None:
    swarm = _make_env(40, sharing_mode=shared.SharingMode.INTENT)
    swarm.start(1, num_robots=2)
    _place(swarm, [(20, 20), (30, 20)], (20, 35))
    observation, _, _, _ = swarm.step([hexgrid.Move.NONE, hexgrid.Move.EAST])
    assert observation[0].channel(observations.Channel.TEAMMATES)[(31, 20)] == 1
    assert observation[0].channel(observations.Channel.CAME_FROM)[(30, 20)] == 1
    assert observation[0].channel(observations.Channel.HEADING)[(32, 20)] == 1
    assert not swarm.robots[0].searched[(31, 20)]


def test_episode_ends_at_step_limit() -> None:
    swarm = _make_env(0)
    swarm.start(2, num_robots=4)
    done = False
    info = None
    while not done:
        _, _, done, info = swarm.step([hexgrid.Move.NONE] * swarm.num_robots)
    assert info
    assert info.step == 400
    assert not info.caught
    with pytest.raises(RuntimeError):
        swarm.step([hexgrid.Move.NONE] * swarm.num_robots)


def _nearest_robot_distance(swarm: world.World) -> int:
    return min(
        hexgrid.distance(swarm.target, robot.position) for robot in swarm.robots
    )


def test_target_starts_outside_every_view() -> None:
    swarm = _make_env(0)
    for seed in range(20):
        swarm.start(seed)
        assert _nearest_robot_distance(swarm) > swarm.config.view_radius


def test_max_target_distance_bounds_the_placement() -> None:
    swarm = _make_env(0)
    for seed in range(20):
        swarm.start(seed, max_target_distance=3)
        assert _nearest_robot_distance(swarm) == 3
        swarm.start(seed, max_target_distance=5)
        assert 2 < _nearest_robot_distance(swarm) <= 5


def test_max_target_distance_in_view_drops_the_floor() -> None:
    swarm = _make_env(0)
    for seed in range(20):
        swarm.start(seed, max_target_distance=2)
        assert 1 <= _nearest_robot_distance(swarm) <= 2
        assert any(robot.has_seen_target for robot in swarm.robots)


def test_in_bounds_channel_marks_the_arena() -> None:
    sim = _make_env(0)
    views = sim.start(0, num_robots=2)
    in_bounds = views[0].channel(observations.Channel.IN_BOUNDS)
    assert np.array_equal(in_bounds.astype(bool), ~GRID.off_grid_mask)


def _place_and_locate(
    swarm: world.World,
    positions: list[hexgrid.AxialCoord],
    target: hexgrid.AxialCoord,
    located: bool = True,
) -> None:
    swarm.start(1, num_robots=len(positions))
    _place(swarm, positions, target)
    swarm.groups = []
    for robot in swarm.robots:
        robot.target_located_at = target if located else None


def test_feature_vector_has_the_declared_width() -> None:
    swarm = _make_env(2)
    _place_and_locate(swarm, [(20, 20), (24, 20)], (23, 23))
    vector = swarm.make_observations()[0].to_vector()
    assert vector.shape == (observations.VECTOR_WIDTH,)


def test_feature_vector_blanks_an_unknown_target() -> None:
    swarm = _make_env(2)
    _place_and_locate(swarm, [(20, 20)], (23, 23), located=False)
    vector = swarm.make_observations()[0].to_vector()
    assert list(vector[0:6]) == [0.0] * 6


def test_feature_vector_bearing_bisects_two_tied_moves() -> None:
    swarm = _make_env(2)
    _place_and_locate(swarm, [(20, 20)], (23, 23))
    vector = swarm.make_observations()[0].to_vector()
    cosine, sine = float(vector[4]), float(vector[5])
    east = hexgrid.bearing(*hexgrid.Move.EAST.value)
    northeast = hexgrid.bearing(*hexgrid.Move.NORTHEAST.value)
    assert vector[0] == 1.0
    assert vector[3] == pytest.approx(6 / (2 * GRID.radius))
    assert cosine**2 + sine**2 == pytest.approx(1.0)
    assert cosine * east[0] + sine * east[1] == pytest.approx(
        cosine * northeast[0] + sine * northeast[1]
    )


def test_feature_vector_ranks_teammates_by_distance() -> None:
    swarm = _make_env(40)
    _place_and_locate(swarm, [(20, 20), (25, 20), (22, 20)], (23, 23))
    swarm.groups = [{0, 1, 2}]
    vector = swarm.make_observations()[0].to_vector()
    span = 2 * GRID.radius
    assert vector[9] == 1.0
    assert vector[10] == pytest.approx(2 / span)
    assert vector[12] == pytest.approx(2 / span)
    assert vector[13] == 1.0
    assert vector[16] == pytest.approx(5 / span)
    assert list(vector[17:21]) == [0.0] * 4
    assert vector[21] == pytest.approx(2 / swarm.config.max_robots)
    assert vector[22] == pytest.approx(1 / swarm.config.max_robots)
    assert vector[23] == 0.0


def _leave_unsearched(
    swarm: world.World, cells: list[hexgrid.AxialCoord]
) -> None:
    for robot in swarm.robots:
        robot.searched[:] = ~swarm.grid.off_grid_mask
        for cell in cells:
            robot.searched[cell] = False


def test_feature_vector_points_at_the_nearest_unsearched_cell() -> None:
    swarm = _make_env(2)
    _place_and_locate(swarm, [(20, 20)], (23, 23))
    _leave_unsearched(swarm, [(26, 20)])
    vector = swarm.make_observations()[0].to_vector()
    span = 2 * GRID.radius
    east = hexgrid.bearing(*hexgrid.Move.EAST.value)
    assert vector[24] == 1.0
    assert vector[25] == pytest.approx(6 / span)
    assert vector[26] == 0.0
    assert vector[27] == pytest.approx(6 / span)
    assert (float(vector[28]), float(vector[29])) == pytest.approx(east)


def test_feature_vector_averages_tied_unsearched_cells() -> None:
    swarm = _make_env(2)
    _place_and_locate(swarm, [(20, 20)], (23, 23))
    _leave_unsearched(swarm, [(26, 20), (14, 20)])
    vector = swarm.make_observations()[0].to_vector()
    assert vector[24] == 1.0
    assert vector[25] == 0.0
    assert vector[26] == 0.0
    assert vector[27] == pytest.approx(6 / (2 * GRID.radius))
    assert float(vector[28]) == 0.0
    assert float(vector[29]) == 0.0


def test_feature_vector_blanks_a_fully_searched_map() -> None:
    swarm = _make_env(2)
    _place_and_locate(swarm, [(20, 20)], (23, 23))
    _leave_unsearched(swarm, [])
    vector = swarm.make_observations()[0].to_vector()
    assert list(vector[24:30]) == [0.0] * 6


def _put_in_contact(swarm: world.World) -> None:
    swarm.groups = [set(range(swarm.num_robots))]


def test_feature_vector_skips_a_cell_a_teammate_is_closer_to() -> None:
    swarm = _make_env(40)
    _place_and_locate(swarm, [(20, 20), (24, 20)], (23, 23))
    _put_in_contact(swarm)
    _leave_unsearched(swarm, [(17, 20), (23, 20)])
    vector = swarm.make_observations()[0].to_vector()
    span = 2 * GRID.radius
    west = hexgrid.bearing(*hexgrid.Move.WEST.value)
    assert vector[24] == 1.0
    assert vector[25] == 0.0
    assert vector[30] == 1.0
    assert vector[31] == pytest.approx(-3 / span)
    assert vector[32] == 0.0
    assert vector[33] == pytest.approx(3 / span)
    assert (float(vector[34]), float(vector[35])) == pytest.approx(west)


def test_feature_vector_blanks_a_homestead_a_teammate_owns() -> None:
    swarm = _make_env(40)
    _place_and_locate(swarm, [(20, 20), (24, 20)], (23, 23))
    _put_in_contact(swarm)
    _leave_unsearched(swarm, [(23, 20)])
    vector = swarm.make_observations()[0].to_vector()
    assert vector[24] == 1.0
    assert list(vector[30:36]) == [0.0] * 6


def test_feature_vector_leaves_a_tied_cell_to_neither_robot() -> None:
    swarm = _make_env(40)
    _place_and_locate(swarm, [(20, 20), (24, 20)], (23, 23))
    _put_in_contact(swarm)
    _leave_unsearched(swarm, [(22, 20)])
    observed = swarm.make_observations()
    assert list(observed[0].to_vector()[30:36]) == [0.0] * 6
    assert list(observed[1].to_vector()[30:36]) == [0.0] * 6


def _claim(swarm: world.World, claims: list[int]) -> None:
    for robot, claim in zip(swarm.robots, claims, strict=True):
        robot.claim = claim


def test_slices_split_the_arena_evenly_from_the_origin() -> None:
    swarm = _make_env(0)
    swarm.start(0, num_robots=4)
    assert swarm.slices[GRID.origin] == 0
    assert np.all(swarm.slices[GRID.off_grid_mask] == -1)
    counts = np.bincount(swarm.slices[~GRID.off_grid_mask])
    assert len(counts) == 4
    assert counts.min() >= 300
    assert counts.max() <= 330
    assert swarm.slices[(30, 20)] == 0
    assert swarm.slices[(20, 30)] == 0
    assert swarm.slices[(10, 30)] == 1
    assert swarm.slices[(10, 20)] == 2
    assert swarm.slices[(30, 10)] == 3


def test_robots_start_by_claiming_the_slice_they_stand_in() -> None:
    swarm = _make_env(0)
    for seed in range(10):
        swarm.start(seed, num_robots=4)
        for robot in swarm.robots:
            assert robot.claim == swarm.slices[robot.position]


def test_claims_travel_with_the_comm_group_only() -> None:
    swarm = _make_env(2)
    swarm.start(1, num_robots=3)
    _place(swarm, [(20, 20), (22, 20), (30, 30)], (20, 35))
    _claim(swarm, [0, 1, 2])
    swarm.step([hexgrid.Move.NONE] * 3)
    assert list(swarm.robots[0].claims) == [-1, 1, -1]
    assert list(swarm.robots[1].claims) == [0, -1, -1]
    assert list(swarm.robots[2].claims) == [-1, -1, -1]


def test_the_lower_index_yields_a_shared_slice() -> None:
    swarm = _make_env(40)
    swarm.start(1, num_robots=2)
    _place(swarm, [(24, 20), (28, 20)], (10, 35))
    _claim(swarm, [0, 0])
    swarm.step([hexgrid.Move.NONE, hexgrid.Move.NONE])
    assert swarm.robots[1].claim == 0
    assert swarm.robots[0].claim == 1


def test_a_yielder_takes_the_slice_of_the_nearest_free_unsearched_cell() -> (
    None
):
    swarm = _make_env(40)
    swarm.start(1, num_robots=3)
    _place(swarm, [(24, 20), (28, 20), (10, 10)], (10, 35))
    _claim(swarm, [0, 0, 1])
    _leave_unsearched(swarm, [(10, 30), (30, 10)])
    swarm.step([hexgrid.Move.NONE] * 3)
    assert swarm.slices[(10, 30)] == 1
    assert swarm.slices[(30, 10)] == 2
    assert swarm.robots[0].claim == 2


def test_a_yielder_with_nothing_free_to_search_has_no_territory() -> None:
    swarm = _make_env(40)
    swarm.start(1, num_robots=2)
    _place(swarm, [(24, 20), (28, 20)], (10, 35))
    _claim(swarm, [0, 0])
    _leave_unsearched(swarm, [(30, 30)])
    observation, _, _, _ = swarm.step([hexgrid.Move.NONE, hexgrid.Move.NONE])
    assert swarm.robots[0].claim == 2
    assert not observation[0].channel(observations.Channel.TERRITORY).any()
    vector = observation[0].to_vector()
    assert list(vector[36:38]) == [-1.0, 0.0]
    assert list(vector[44:52]) == [0.0] * 8


def test_territory_channel_and_vector_show_the_claims() -> None:
    swarm = _make_env(40)
    swarm.start(1, num_robots=3)
    _place(swarm, [(24, 20), (10, 30), (10, 10)], (30, 10))
    _claim(swarm, [0, 1, 2])
    _leave_unsearched(swarm, [(30, 20), (10, 30)])
    observation, _, _, _ = swarm.step([hexgrid.Move.NONE] * 3)
    territory = observation[0].channel(observations.Channel.TERRITORY)
    assert np.array_equal(territory.astype(bool), swarm.slices == 0)
    vector = observation[0].to_vector()
    assert list(vector[36:44]) == [1.0, -1.0, -1.0] + [0.0] * 5
    assert float(vector[44]) == pytest.approx(0.5)
    assert float(vector[45]) == pytest.approx(np.sqrt(3) / 2)
    span = 2 * GRID.radius
    east = hexgrid.bearing(*hexgrid.Move.EAST.value)
    assert vector[46] == 1.0
    assert vector[49] == pytest.approx(6 / span)
    assert (float(vector[50]), float(vector[51])) == pytest.approx(east)


def test_new_cells_in_the_claimed_slice_pay_double() -> None:
    swarm = _make_env(0)
    config = swarm.config
    swarm.start(0, num_robots=2)
    _place(swarm, [(20, 26), (12, 12)], (30, 10))
    _claim(swarm, [0, 2])
    assert np.all(swarm.slices[GRID.indices_within_reach_of((20, 26), 2)] == 0)
    _, rewards, _, _ = swarm.step([hexgrid.Move.NONE, hexgrid.Move.NONE])
    assert rewards[0] == pytest.approx(
        2 * 19 * config.coverage_reward - config.idle_penalty
    )
    assert rewards[1] == pytest.approx(
        19 * config.coverage_reward - config.idle_penalty
    )
