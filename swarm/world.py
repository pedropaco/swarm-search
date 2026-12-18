"""Simulation environment."""

import dataclasses
import math
from collections.abc import Sequence

import numpy as np
from scipy.sparse import csgraph

from swarm import hexgrid, observations, shared, world_config

type Coord = hexgrid.AxialCoord

_NEAREST_TEAMMATES = 3
_TERRITORY_BOOST = 2.0
_SLICE_SLOTS = 8


@dataclasses.dataclass
class Robot:
    # Cell the robot stands on.
    position: Coord
    # Boolean grid of the cells this robot knows have been searched.
    searched: np.ndarray
    # How many cells away the robot can see.
    view_radius: int
    # Cell the robot was on before its last move.
    came_from: Coord | None = None
    # Cell the robot would reach by repeating its last move.
    heading: Coord | None = None
    # Where the robot believes the target is, if it knows.
    target_located_at: Coord | None = None
    has_seen_target: bool = False
    claim: int = 0
    claims: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )


class World:
    def __init__(
        self,
        config: world_config.WorldConfig,
        grid: hexgrid.HexGrid,
    ) -> None:
        if grid.radius != config.grid_radius:
            raise ValueError(
                f"grid radius {grid.radius} does not match "
                f"grid_radius {config.grid_radius}"
            )
        if config.max_robots > _SLICE_SLOTS:
            raise ValueError(
                f"max_robots {config.max_robots} exceeds the "
                f"{_SLICE_SLOTS} slice slots"
            )
        self.config = config
        self.grid = grid
        self._rng = np.random.default_rng()
        self._clear_episode()

    def _clear_episode(self) -> None:
        """Zero out the map."""
        self.robots: list[Robot] = []
        self.target: Coord = self.grid.origin
        self.team_map = np.zeros((self.grid.size, self.grid.size), dtype=bool)
        self.slices = np.full(self.team_map.shape, -1, dtype=np.int64)
        self.groups: list[set[int]] = []
        self.step_count = 0
        self.caught = False
        self.done = False

    @property
    def num_robots(self) -> int:
        return len(self.robots)

    @property
    def swarm(self) -> shared.SwarmSetup:
        return shared.SwarmSetup(
            num_robots=self.num_robots,
            communication_range=self.config.communication_range,
            sharing_mode=self.config.sharing_mode,
        )

    def start(
        self,
        seed: int,
        num_robots: int | None = None,
        max_target_distance: int | None = None,
    ) -> observations.ObservationsArray:
        self._rng = np.random.default_rng(seed)
        if num_robots is None:
            low = self.config.min_robots
            high = self.config.max_robots
            num_robots = int(self._rng.integers(low, high + 1))
        self._clear_episode()
        # Place the swarm robots.
        chosen = self._rng.choice(
            len(self.grid.cells), num_robots, replace=False
        )
        self.robots = [
            self._new_robot(self.grid.cells[index], num_robots)
            for index in chosen
        ]
        self.slices = self._slice_map(num_robots)
        for robot in self.robots:
            robot.claim = int(self.slices[robot.position])
        # Place the target.
        self.target = self._target_location(max_target_distance)
        self._search_and_share()
        return self.make_observations()

    def _new_robot(self, position: Coord, num_robots: int) -> Robot:
        searched = np.zeros((self.grid.size, self.grid.size), dtype=bool)
        return Robot(
            position=position,
            searched=searched,
            view_radius=self.config.view_radius,
            claims=np.full(num_robots, -1, dtype=np.int64),
        )

    def _slice_map(self, num_slices: int) -> np.ndarray:
        qs, rs = np.indices(self.team_map.shape)
        dq = qs - self.grid.origin[0]
        dr = rs - self.grid.origin[1]
        angle = np.arctan2(1.5 * dr, math.sqrt(3) * (dq + dr / 2))
        turns = (angle % math.tau) / math.tau
        slices = np.floor(turns * num_slices).astype(np.int64)
        slices[slices == num_slices] = 0
        slices[self.grid.off_grid_mask] = -1
        return slices

    def step(self, actions: Sequence[Coord]) -> shared.StepResult:
        if self.done:
            raise RuntimeError("Already done. Call start() to start again.")
        self.step_count += 1
        origins = [robot.position for robot in self.robots]
        known_targets = [robot.target_located_at for robot in self.robots]
        for index in self._rng.permutation(self.num_robots):
            self._move_robot(int(index), actions[index])
            if self.caught:
                break
        closed = self._distance_closed(origins, known_targets)
        knew_target = np.array([bool(target) for target in known_targets])
        stalled = knew_target & (closed == 0)
        idle = np.array(
            [
                robot.position == origin
                for robot, origin in zip(self.robots, origins, strict=True)
            ]
        )
        self._move_target()
        new_cells, first_sightings = self._search_and_share()
        rewards = (
            self.config.coverage_reward * new_cells
            + self.config.closing_reward * closed
            - self.config.stall_penalty * stalled
            - self.config.idle_penalty * idle
            + self.config.sighting_reward * first_sightings
            - self.config.step_penalty
        )
        if self.caught:
            for index, robot in enumerate(self.robots):
                if robot.position == self.target:
                    rewards[index] += self.config.catch_reward
        self.done = self.caught or self.step_count >= self.config.step_limit
        info = shared.StepInfo(
            caught=self.caught,
            step=self.step_count,
            coverage=float(self.team_map.sum()) / len(self.grid.cells),
        )
        return shared.StepResult(
            self.make_observations(), rewards, self.done, info
        )

    def make_observations(self) -> observations.ObservationsArray:
        views = []
        for index in range(self.num_robots):
            observation = observations.blank(self.grid.size)
            self._fill_channels(observation.to_array(), index)
            self._fill_vector(observation.to_vector(), index)
            views.append(observation)
        return views

    def known_teammates(self, index: int) -> set[int]:
        """Return all robots that are in contact."""
        known = set()
        # Add robots in comm range.
        for group in self.groups:
            if index in group:
                known = set(group)
        robot = self.robots[index]
        # Add robots in view range.
        for i, other_robot in enumerate(self.robots):
            if (
                hexgrid.distance(robot.position, other_robot.position)
                <= robot.view_radius
            ):
                known.add(i)
        known.discard(index)
        return known

    def _fill_channels(
        self, channels: observations.ChannelArray, index: int
    ) -> None:
        """Write one robot's view of the world into its observation channels.

        The channels hold the arena's extent, the robot's own searched map,
        position and claimed slice, the position, last cell and heading of
        every known teammate, and the target if the robot knows where it is.

        Args:
            channels: The blank observation array to fill in place.
            index: Which robot the observation is for.
        """
        robot = self.robots[index]
        channels[observations.Channel.IN_BOUNDS] = ~self.grid.off_grid_mask
        channels[observations.Channel.SEARCHED] = robot.searched
        channels[observations.Channel.SELF][robot.position] = 1
        channels[observations.Channel.TERRITORY] = self.slices == robot.claim
        for other in self.known_teammates(index):
            teammate = self.robots[other]
            channels[observations.Channel.TEAMMATES][teammate.position] = 1
            if teammate.came_from:
                channels[observations.Channel.CAME_FROM][teammate.came_from] = 1
            if teammate.heading:
                channels[observations.Channel.HEADING][teammate.heading] = 1
        if robot.target_located_at:
            channels[observations.Channel.TARGET] = self.grid.proximity_to(
                robot.target_located_at, robot.view_radius + 1
            )

    def _fill_vector(
        self, vector: observations.ChannelArray, index: int
    ) -> None:
        robot = self.robots[index]
        span = 2 * self.grid.radius
        vector[0:6] = self._target_features(robot, span)
        vector[6:9] = self._self_features(robot)
        vector[9:23] = self._teammate_features(index, span)
        vector[23] = self.step_count / self.config.step_limit
        vector[24:30] = self._frontier_features(robot, span)
        vector[30:36] = self._homestead_features(index, span)
        vector[36:44] = self._claim_features(index)
        vector[44:46] = self._bisector(robot.claim)
        vector[46:52] = self._patrol_features(robot, span)

    def _target_features(self, robot: Robot, span: int) -> list[float]:
        located_at = robot.target_located_at
        if not located_at:
            return [0.0] * 6
        dq = located_at[0] - robot.position[0]
        dr = located_at[1] - robot.position[1]
        cosine, sine = hexgrid.bearing(dq, dr)
        distance = hexgrid.distance(robot.position, located_at)
        return [1.0, dq / span, dr / span, distance / span, cosine, sine]

    def _frontier_features(self, robot: Robot, span: int) -> list[float]:
        unsearched = ~robot.searched & ~self.grid.off_grid_mask
        return self._nearest_cell_features(robot, unsearched, span)

    def _patrol_features(self, robot: Robot, span: int) -> list[float]:
        mask = ~robot.searched & (self.slices == robot.claim)
        return self._nearest_cell_features(robot, mask, span)

    def _claim_features(self, index: int) -> list[float]:
        robot = self.robots[index]
        features = [0.0] * _SLICE_SLOTS
        for other, claim in enumerate(robot.claims):
            if other != index and 0 <= claim < self.num_robots:
                features[claim] = -1.0
        if robot.claim < self.num_robots:
            features[robot.claim] = 1.0
        return features

    def _bisector(self, claim: int) -> list[float]:
        if claim >= self.num_robots:
            return [0.0, 0.0]
        angle = (claim + 0.5) * math.tau / self.num_robots
        return [math.cos(angle), math.sin(angle)]

    def _nearest_cell_features(
        self, robot: Robot, mask: np.ndarray, span: int
    ) -> list[float]:
        if not mask.any():
            return [0.0] * 6
        distances = self.grid.distances_from(robot.position)
        nearest = int(distances[mask].min())
        qs, rs = np.nonzero(mask & (distances == nearest))
        dq = float(qs.mean()) - robot.position[0]
        dr = float(rs.mean()) - robot.position[1]
        cosine, sine = hexgrid.bearing(dq, dr)
        return [
            1.0,
            dq / span,
            dr / span,
            nearest / span,
            cosine,
            sine,
        ]

    def _homestead_features(self, index: int, span: int) -> list[float]:
        robot = self.robots[index]
        mine = ~robot.searched & ~self.grid.off_grid_mask
        if not mine.any():
            return [0.0] * 6
        distances = self.grid.distances_from(robot.position)
        for other in self.known_teammates(index):
            position = self.robots[other].position
            mine &= distances < self.grid.distances_from(position)
        return self._nearest_cell_features(robot, mine, span)

    def _self_features(self, robot: Robot) -> list[float]:
        radius = self.grid.radius
        origin = self.grid.origin
        room = radius - hexgrid.distance(robot.position, origin)
        return [
            (robot.position[0] - origin[0]) / radius,
            (robot.position[1] - origin[1]) / radius,
            room / radius,
        ]

    def _teammate_features(self, index: int, span: int) -> list[float]:
        robot = self.robots[index]
        known = self.known_teammates(index)
        ranked = sorted(
            (
                hexgrid.distance(robot.position, self.robots[other].position),
                self.robots[other].position,
            )
            for other in known
        )
        features: list[float] = []
        for distance, position in ranked[:_NEAREST_TEAMMATES]:
            features.extend(
                [
                    1.0,
                    (position[0] - robot.position[0]) / span,
                    (position[1] - robot.position[1]) / span,
                    distance / span,
                ]
            )
        features.extend([0.0] * (4 * _NEAREST_TEAMMATES - len(features)))
        in_view = [
            distance for distance, _ in ranked if distance <= robot.view_radius
        ]
        features.append(len(known) / self.config.max_robots)
        features.append(len(in_view) / self.config.max_robots)
        return features

    def _distance_closed(
        self,
        origins: Sequence[Coord],
        known_targets: Sequence[Coord | None],
    ) -> np.ndarray:
        closed = np.zeros(self.num_robots, dtype=np.float64)
        for index, robot in enumerate(self.robots):
            target = known_targets[index]
            if not target:
                continue
            closed[index] = hexgrid.distance(
                origins[index], target
            ) - hexgrid.distance(robot.position, target)
        return closed

    def _occupied_cells(self) -> set[Coord]:
        return {robot.position for robot in self.robots}

    def _target_location(self, max_distance: int | None) -> Coord:
        view_radius = self.config.view_radius
        if max_distance is None:
            min_distance = view_radius + 1
        else:
            min_distance = 1 if max_distance <= view_radius else view_radius + 1
        locations = []
        for cell in self.grid.cells:
            nearest = min(
                hexgrid.distance(cell, robot.position) for robot in self.robots
            )
            if nearest < min_distance:
                continue
            if max_distance is not None and nearest > max_distance:
                continue
            locations.append(cell)
        # In theory, a small grid or large swarm could result in an empty
        # list and a ValueError, but let it slide for this project.
        return locations[int(self._rng.integers(len(locations)))]

    def _move_robot(self, index: int, move: Coord) -> None:
        robot = self.robots[index]
        position = robot.position
        if move == hexgrid.Move.NONE:
            robot.came_from = position
            robot.heading = None
            return
        destination = hexgrid.step(position, move)
        is_free = self.grid.is_inbounds(destination)
        is_free = is_free and destination not in self._occupied_cells()
        if not is_free:
            robot.came_from = position
            robot.heading = None
            return
        robot.position = destination
        robot.came_from = position
        next_cell = hexgrid.step(destination, move)
        if self.grid.is_inbounds(next_cell):
            robot.heading = next_cell
        else:
            robot.heading = None
        if destination == self.target:
            self.caught = True

    def _move_target(self) -> None:
        """Move the target in a random direction, if it is its turn."""
        if self.caught:
            return
        if self.config.target_mode != shared.TargetMode.MOVING:
            return
        if self.step_count % self.config.target_move_every != 0:
            return
        occupied = self._occupied_cells()
        options = []
        for cell in self.grid.neighbors_of(self.target):
            if cell not in occupied:
                options.append(cell)
        if options:
            self.target = options[int(self._rng.integers(len(options)))]

    def _search_and_share(self) -> tuple[np.ndarray, np.ndarray]:
        """Let every robot search its view, then share within each group.

        Each robot marks the cells it can see as searched and notes the
        target if it is in view. Robots within communication range of one
        another, directly or through a chain, then pool what the sharing
        mode allows.

        Returns:
            Each robot's coverage credit, one per cell it searched for the
            first time and _TERRITORY_BOOST per such cell inside its own
            slice, and a 1 for each robot who has spotted the target for
            the first time.
        """
        new_cells = np.zeros(self.num_robots, dtype=np.float64)
        first_sightings = np.zeros(self.num_robots, dtype=np.float64)
        for index, robot in enumerate(self.robots):
            qs, rs = self.grid.indices_within_reach_of(
                robot.position, robot.view_radius
            )
            fresh = ~robot.searched[qs, rs]
            inside = self.slices[qs, rs] == robot.claim
            new_cells[index] = np.count_nonzero(fresh) + (
                _TERRITORY_BOOST - 1
            ) * np.count_nonzero(fresh & inside)
            robot.searched[qs, rs] = True
            self.team_map[qs, rs] = True
            is_in_view = (
                hexgrid.distance(robot.position, self.target)
                <= robot.view_radius
            )
            robot.target_located_at = self.target if is_in_view else None
            if is_in_view and not robot.has_seen_target:
                robot.has_seen_target = True
                first_sightings[index] = 1
        self.groups = self._compute_networks()
        for group in self.groups:
            self._share_in_group(sorted(group))
        self._resolve_claims()
        return new_cells, first_sightings

    def _resolve_claims(self) -> None:
        for index, robot in enumerate(self.robots):
            is_contested = any(
                robot.claims[other] == robot.claim
                for other in range(index + 1, self.num_robots)
            )
            if robot.claim < self.num_robots and not is_contested:
                continue
            taken = np.delete(robot.claims, index)
            robot.claim = self._nearest_free_slice(robot, taken)

    def _nearest_free_slice(self, robot: Robot, taken: np.ndarray) -> int:
        free = (self.slices >= 0) & ~np.isin(self.slices, taken)
        unsearched = ~robot.searched & free
        if not unsearched.any():
            return self.num_robots
        distances = self.grid.distances_from(robot.position)
        nearest = distances[unsearched].min()
        candidates = self.slices[unsearched & (distances == nearest)]
        return int(np.bincount(candidates).argmax())

    def _compute_networks(self) -> list[set[int]]:
        """Partition the robots into communication groups.

        Two robots are in the same group if they are within communication
        range of each other, directly or through a chain of other robots.

        Returns:
            The groups as sets of robot indices; every robot is in one.
        """
        positions = np.array([robot.position for robot in self.robots])
        dq = positions[:, 0, None] - positions[None, :, 0]
        dr = positions[:, 1, None] - positions[None, :, 1]
        distances = (np.abs(dq) + np.abs(dr) + np.abs(dq + dr)) // 2
        in_range = distances <= self.config.communication_range
        count, labels = csgraph.connected_components(in_range, directed=False)
        groups: list[set[int]] = [set() for _ in range(count)]
        for index, label in enumerate(labels):
            groups[label].add(index)
        return groups

    def _share_in_group(self, members: list[int]) -> None:
        """Pool what the sharing mode allows among one group's robots.

        Every member learns the others' territory claims. In MAPS mode
        every member gets the union of the group's searched maps. With a
        moving target, a sighting by any member is passed to all of them.

        Args:
            members: Indices of the robots in the group.
        """
        if len(members) < 2:
            return
        robots = [self.robots[index] for index in members]
        for index in members:
            for other in members:
                if other != index:
                    self.robots[index].claims[other] = self.robots[other].claim
        if self.config.sharing_mode == shared.SharingMode.MAPS:
            merged = np.logical_or.reduce([robot.searched for robot in robots])
            for robot in robots:
                robot.searched[:] = merged
        if self.config.target_mode == shared.TargetMode.MOVING:
            if any(robot.target_located_at for robot in robots):
                for robot in robots:
                    robot.target_located_at = self.target
