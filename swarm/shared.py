"""Interfaces the world and its runners code against."""

import dataclasses
import enum
from collections.abc import Callable
from typing import NamedTuple, Protocol

import numpy as np

from swarm import hexgrid, observations

# Distances within which two robots can talk. Runners sweep these by default,
# charts group results by them. 0 isolates each robot. 40 is the furthest two
# cells can be apart on a radius-20 grid, so this represents full conection.
COMM_RANGES: tuple[int, ...] = (0, 1, 2, 3, 5, 10, 40)


class CsvRecord(Protocol):
    """A value that can flatten itself into one row of a CSV."""

    def flatdict(self) -> dict[str, object]: ...


class SharingMode(enum.StrEnum):
    """What a pair of robots within communication range exchanges."""

    # Robots in contact see each other's positions and headings.
    INTENT = "intent"
    # Like INTENT, but Robots also merge their searched maps.
    MAPS = "maps"


class TargetMode(enum.StrEnum):
    """How the target behaves once the episode starts."""

    # The target stays where it was placed.
    STATIC = "static"
    # The target random-walks to a free neighbouring cell.
    MOVING = "moving"


class Strategy(Protocol):
    """A policy that turns one robot's observation into a move."""

    name: str

    def decide(
        self, observation: observations.Observation, rng: np.random.Generator
    ) -> hexgrid.Move: ...


# Makes one Strategy.
type StrategyFactory = Callable[[], Strategy]


@dataclasses.dataclass
class SwarmSetup:
    """The swarm configuration one run held fixed."""

    # How many robots searched.
    num_robots: int
    # How many cells away two robots could talk to each other.
    communication_range: int
    # What robots in contact shared with each other.
    sharing_mode: SharingMode


@dataclasses.dataclass
class StepInfo:
    """Episode progress reported alongside every step."""

    # Whether the target has been caught.
    caught: bool
    # Steps taken so far; 0 is the start.
    step: int
    # Fraction of the arena searched by anyone.
    coverage: float


class StepResult(NamedTuple):
    """What the world returns from a single step."""

    observations: observations.ObservationsArray
    rewards: np.ndarray
    done: bool
    info: StepInfo
