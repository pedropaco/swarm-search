"""Rules-based strategies for choosing a robot's next move."""

import abc
import math

import numpy as np

from swarm import behaviors, hexgrid, observations, shared


class BaseStrategy(shared.Strategy, abc.ABC):
    """Choose a robot's next move from what it can observe.

    A strategy sees only the observation it is given each step.
    Args:
        grid: The arena the robot moves in.
        view_radius: How far the robot can see, in cells.
    """

    name: str

    def __init__(self, grid: hexgrid.HexGrid, view_radius: int) -> None:
        self.grid = grid
        self.view_radius = view_radius

    @abc.abstractmethod
    def decide(
        self, observation: observations.Observation, rng: np.random.Generator
    ) -> hexgrid.Move: ...


class RuleBasedStrategy(BaseStrategy):
    """Choose a move by fixed rules, trying each in turn.

    The strategy has three parts:
      1. Head for the target if it is in view.
      2. Explore, by a rule each subclass provides.
      3. Random walk as a fallback.
    """

    def decide(
        self, observation: observations.Observation, rng: np.random.Generator
    ) -> hexgrid.Move:
        knowledge = observations.Knowledge(
            self.grid, self.view_radius, observation
        )
        move = self._chase(knowledge, rng)
        if not move:
            move = self._explore(knowledge, rng)
        if not move:
            move = self._random_walk(rng)
        return move

    def _chase(
        self, knowledge: observations.Knowledge, rng: np.random.Generator
    ) -> hexgrid.Move | None:
        if target := knowledge.seen_target():
            return self._move_toward(knowledge, target, rng)
        return None

    @abc.abstractmethod
    def _explore(
        self, knowledge: observations.Knowledge, rng: np.random.Generator
    ) -> hexgrid.Move | None: ...

    def _random_walk(self, rng: np.random.Generator) -> hexgrid.Move:
        choices = hexgrid.DIRECTIONS
        return choices[int(rng.integers(len(choices)))]

    def _move_toward(
        self,
        knowledge: observations.Knowledge,
        goal: hexgrid.AxialCoord,
        rng: np.random.Generator,
    ) -> hexgrid.Move:
        return _compute_direction(
            knowledge.position,
            goal,
            set(knowledge.teammates),
            knowledge.grid,
            rng,
        )


class RandomWalk(RuleBasedStrategy):
    """Step in a random direction, never staying put."""

    name = "random_walk"

    def _explore(
        self,
        knowledge: observations.Knowledge,
        rng: np.random.Generator,
    ) -> hexgrid.Move | None:
        return None


class Spacing(RuleBasedStrategy):
    """Move away from teammates in view while staying inside the arena."""

    name = "spacing"

    # Repulsian strength
    _ALPHA = 1.0
    # Threshold for acting
    _MIN_GAIN = 0.05

    def _explore(
        self, knowledge: observations.Knowledge, rng: np.random.Generator
    ) -> hexgrid.Move | None:
        position = knowledge.position
        teammates = knowledge.teammates_in_view()
        grid = knowledge.grid
        current = behaviors.area_coverage(
            position, position, teammates, self._ALPHA, grid
        )
        best_gain = self._MIN_GAIN
        best_moves: list[hexgrid.Move] = []
        for move in hexgrid.DIRECTIONS:
            cell = hexgrid.step(position, move)
            if cell in teammates or not grid.is_inbounds(cell):
                continue
            gain = current - behaviors.area_coverage(
                cell, position, teammates, self._ALPHA, grid
            )
            if math.isclose(gain, best_gain):
                best_moves.append(move)
            elif gain > best_gain:
                best_gain = gain
                best_moves = [move]
        if not best_moves:
            return None
        return best_moves[int(rng.integers(len(best_moves)))]


class NearestUnsearched(RuleBasedStrategy):
    """Head for the nearest cell not known to be searched or claimed."""

    name = "nearest_unsearched"

    def _explore(
        self, knowledge: observations.Knowledge, rng: np.random.Generator
    ) -> hexgrid.Move | None:
        grid = knowledge.grid
        unsearched = ~(knowledge.searched.astype(bool) | grid.off_grid_mask)
        if not unsearched.any():
            return None
        claimed = self._claimed_by_teammates(grid, knowledge.headings)
        candidates = unsearched & ~claimed
        if not candidates.any():
            candidates = unsearched
        distances = np.where(
            candidates,
            grid.distances_from(knowledge.position),
            np.iinfo(np.int64).max,
        )
        nearest = np.argwhere(distances == distances.min())
        q, r = nearest[int(rng.integers(len(nearest)))]
        return self._move_toward(knowledge, (int(q), int(r)), rng)

    def _claimed_by_teammates(
        self, grid: hexgrid.HexGrid, headings: list[hexgrid.AxialCoord]
    ) -> np.ndarray:
        """Cells that other teammates are intending to travel toward."""
        claimed = np.zeros_like(grid.off_grid_mask)
        for heading in headings:
            claimed |= grid.distances_from(heading) <= self.view_radius
        return claimed


def _compute_direction(
    start: hexgrid.AxialCoord,
    goal: hexgrid.AxialCoord,
    blocked: set[hexgrid.AxialCoord],
    grid: hexgrid.HexGrid,
    rng: np.random.Generator,
) -> hexgrid.Move:
    """Choose the move that brings a robot closer to its goal.

    Blocked spaces are never chosen. Ties are broken by random selection.

    Args:
        start: The robot's current cell.
        goal: The cell to approach.
        blocked: Cells that may not be entered.
        grid: The arena.
        rng: Random number generator.

    Returns:
        The chosen move, or ``Move.NONE`` if no neighbour is closer to
        the goal than ``start``.
    """
    current = hexgrid.distance(start, goal)
    best_distance = current
    best_cells = []
    # Put some brief effort in finding the best way to the goal.
    for other_cell in grid.neighbors_of(start):
        if other_cell in blocked:
            continue
        dist = hexgrid.distance(other_cell, goal)
        if dist < best_distance:
            best_distance = dist
            best_cells = [other_cell]
        elif dist == best_distance and dist < current:
            best_cells.append(other_cell)
    if not best_cells:
        return hexgrid.Move.NONE
    return hexgrid.direction_between(
        start,
        best_cells[int(rng.integers(len(best_cells)))],
    )
