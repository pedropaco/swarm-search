"""Runs simulations and tabulates results."""

import dataclasses
import pathlib
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from swarm import hexgrid, observations, shared, world, world_config

type StepCallback = Callable[[world.World], None]


@dataclasses.dataclass
class EpisodeResult:
    # Name of the strategy every robot ran.
    strategy: str
    # Swarm size and communication settings for the episode.
    swarm: shared.SwarmSetup
    # Whether the target stayed still or moved.
    target_mode: shared.TargetMode
    # Seed that placed the robots and the target.
    seed: int
    # Outcome reported by the world on the final step.
    info: shared.StepInfo

    def flatdict(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            **dataclasses.asdict(self.swarm),
            "target_mode": self.target_mode,
            "seed": self.seed,
            "caught": self.info.caught,
            "steps": self.info.step,
            "coverage": self.info.coverage,
        }


def decide_all(
    strategies: Sequence[shared.Strategy],
    views: observations.ObservationsArray,
    rng: np.random.Generator,
) -> list[hexgrid.Move]:
    """Determine the next move for each robot, in robot order."""
    return [
        strategy.decide(view, rng)
        for strategy, view in zip(strategies, views, strict=True)
    ]


def run_episode(
    config: world_config.WorldConfig,
    grid: hexgrid.HexGrid,
    build_strategy: shared.StrategyFactory,
    seed: int,
    num_robots: int | None = None,
    on_step: StepCallback | None = None,
) -> EpisodeResult:
    """Run one episode to the catch or the step limit.

    Every robot runs its own instance of the same strategy. The seed
    places the robots and the target and drives the strategies' random
    choices, so the same arguments always replay the same episode.

    Returns:
        The swarm setup and the world's final step info.
    """
    sim = world.World(config, grid)
    rng = np.random.default_rng(seed)
    views = sim.start(seed, num_robots=num_robots)
    strategies = [build_strategy() for _ in range(sim.num_robots)]
    if on_step:
        on_step(sim)
    while True:
        views, _, done, info = sim.step(decide_all(strategies, views, rng))
        if on_step:
            on_step(sim)
        if done:
            return EpisodeResult(
                strategy=strategies[0].name,
                swarm=sim.swarm,
                target_mode=config.target_mode,
                seed=seed,
                info=info,
            )


def run_episodes(
    config: world_config.WorldConfig,
    grid: hexgrid.HexGrid,
    build_strategy: shared.StrategyFactory,
    seeds: Sequence[int],
    num_robots: int | None = None,
) -> list[EpisodeResult]:
    """Run one episode per seed with the same settings.

    Returns:
        One result per seed, in the same order.
    """
    return [
        run_episode(config, grid, build_strategy, seed, num_robots)
        for seed in seeds
    ]


def results_frame(results: Sequence[EpisodeResult]) -> pd.DataFrame:
    return pd.DataFrame([result.flatdict() for result in results])


def write_csv(
    rows: Sequence[shared.CsvRecord],
    path: pathlib.Path,
) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row.flatdict() for row in rows])
    frame.to_csv(path, index=False)
    return path


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(
        ["strategy", "sharing_mode", "communication_range", "target_mode"],
        sort=True,
    )
    summary = grouped.agg(
        catch_rate=("caught", "mean"),
        mean_steps=("steps", "mean"),
        mean_coverage=("coverage", "mean"),
        episodes=("seed", "size"),
    )
    return summary.reset_index()
