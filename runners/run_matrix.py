"""Evaluate every strategy on the test seeds and write the results CSVs."""

import argparse
import concurrent.futures
import dataclasses
import functools
import itertools
import os
import pathlib
import time
from collections.abc import Iterator, Sequence

import torch

from swarm import (
    dqn,
    hexgrid,
    shared,
    sim_runner,
    strategies,
    world,
    world_config,
)

SharingMode = shared.SharingMode
Strategy = shared.Strategy
StrategyFactory = shared.StrategyFactory
SwarmSetup = shared.SwarmSetup
TargetMode = shared.TargetMode

COMM_RANGES = shared.COMM_RANGES
TEST_SEED_START = 30_000
TEST_EPISODES = 200
FLAT_STRATEGIES = (strategies.RandomWalk, strategies.Spacing)
RANGE_STRATEGIES = (strategies.NearestUnsearched,)
SAMPLE_EPISODES = 20


@dataclasses.dataclass
class _PositionRecord:
    """A recording of one robot's position at one step of an episode."""

    # Name of the strategy this robot ran.
    strategy: str
    # Swarm size and communication settings for the episode.
    swarm: SwarmSetup
    # Seed that placed the robots and the target.
    seed: int
    # Step count when the positions were recorded; 0 is the start.
    step: int
    # Index of the robot this row describes.
    robot: int
    # Axial cell the robot stood on.
    position: hexgrid.AxialCoord
    # Axial cell the target stood on.
    target: hexgrid.AxialCoord
    # Whether the target had been caught by this step.
    caught: bool

    def flatdict(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            **dataclasses.asdict(self.swarm),
            "seed": self.seed,
            "step": self.step,
            "robot": self.robot,
            "robot_q": self.position[0],
            "robot_r": self.position[1],
            "target_q": self.target[0],
            "target_r": self.target[1],
            "caught": self.caught,
        }


@dataclasses.dataclass
class EpisodeBatch:
    """A batch of evaluation episodes that share one configuration.

    Each batch runs start to finish in a worker process: one strategy at
    one communication range and sharing mode, over a chunk of seeds.
    """

    strategy: type[Strategy]
    sharing_mode: SharingMode
    communication_range: int
    target_mode: TargetMode
    seeds: tuple[int, ...]
    # When set, the robots run the DQN policy from this checkpoint and
    # the strategy field is ignored.
    weights: pathlib.Path | None = None


def _run_batch(batch: EpisodeBatch) -> list[sim_runner.EpisodeResult]:
    torch.set_num_threads(1)
    settings = world_config.WorldConfig(
        communication_range=batch.communication_range,
        sharing_mode=batch.sharing_mode,
        target_mode=batch.target_mode,
    )
    grid = hexgrid.HexGrid(settings.grid_radius)
    build_strategy: StrategyFactory
    if batch.weights:
        build_strategy = functools.partial(
            dqn.DQNPolicy, batch.weights, grid.size
        )
    else:
        build_strategy = functools.partial(
            batch.strategy, grid, settings.view_radius
        )
    return sim_runner.run_episodes(settings, grid, build_strategy, batch.seeds)


def _build_batches(
    ranges: Sequence[int],
    modes: Sequence[SharingMode],
    target_modes: Sequence[TargetMode],
    seeds: Sequence[int],
    chunk: int,
    weights: pathlib.Path | None,
) -> list[EpisodeBatch]:
    chunks = [tuple(seeds[i : i + chunk]) for i in range(0, len(seeds), chunk)]
    permutations = itertools.chain(
        itertools.product(
            FLAT_STRATEGIES,
            (SharingMode.INTENT,),
            (0,),
            target_modes,
            chunks,
            (None,),
        ),
        itertools.product(
            RANGE_STRATEGIES, modes, ranges, target_modes, chunks, (None,)
        ),
    )
    batches = [EpisodeBatch(*args) for args in permutations]
    if weights:
        batches.extend(
            EpisodeBatch(*args)
            for args in itertools.product(
                (dqn.DQNPolicy,),
                modes,
                ranges,
                target_modes,
                chunks,
                (weights,),
            )
        )
    return batches


def _run_batches(
    batches: Sequence[EpisodeBatch], workers: int
) -> Iterator[list[sim_runner.EpisodeResult]]:
    if workers <= 1:
        yield from map(_run_batch, batches)
        return
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        yield from pool.map(_run_batch, batches)


def _position_logger(
    log: list[_PositionRecord], strategy_name: str, seed: int
) -> sim_runner.StepCallback:
    """Build a step callback that appends one record per robot."""

    def record(sim: world.World) -> None:
        for index, robot in enumerate(sim.robots):
            log.append(
                _PositionRecord(
                    strategy=strategy_name,
                    swarm=sim.swarm,
                    seed=seed,
                    step=sim.step_count,
                    robot=index,
                    position=robot.position,
                    target=sim.target,
                    caught=sim.caught,
                )
            )

    return record


def _replay_sample(seeds: Sequence[int], path: pathlib.Path) -> None:
    """Replay a few nearest-unsearched episodes into a position CSV."""
    settings = world_config.WorldConfig(
        communication_range=2, sharing_mode=SharingMode.MAPS
    )
    grid = hexgrid.HexGrid(settings.grid_radius)
    build_strategy = functools.partial(
        strategies.NearestUnsearched, grid, settings.view_radius
    )
    log: list[_PositionRecord] = []
    for seed in seeds[:SAMPLE_EPISODES]:
        sim_runner.run_episode(
            settings,
            grid,
            build_strategy,
            seed,
            on_step=_position_logger(
                log, strategies.NearestUnsearched.name, seed
            ),
        )
    sim_runner.write_csv(log, path)


def _args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-start", type=int, default=TEST_SEED_START)
    parser.add_argument("--episodes", type=int, default=TEST_EPISODES)
    parser.add_argument("--ranges", default=",".join(map(str, COMM_RANGES)))
    parser.add_argument("--modes", default=",".join(SharingMode))
    parser.add_argument("--target-mode", default=str(TargetMode.STATIC))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--chunk", type=int, default=25)
    parser.add_argument(
        "--out", type=pathlib.Path, default=pathlib.Path("working/eval.csv")
    )
    parser.add_argument(
        "--sample",
        type=pathlib.Path,
        default=pathlib.Path("working/sample_episodes.csv"),
    )
    parser.add_argument("--weights", type=pathlib.Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _args()
    ranges = [int(value) for value in args.ranges.split(",")]

    modes = [SharingMode(value) for value in args.modes.split(",")]
    target_modes = [TargetMode(value) for value in args.target_mode.split(",")]
    seeds = list(
        range(
            args.seed_start,
            args.seed_start + args.episodes,
        )
    )
    batches = _build_batches(
        ranges, modes, target_modes, seeds, args.chunk, args.weights
    )
    started = time.perf_counter()
    results: list[sim_runner.EpisodeResult] = []

    # Run everything
    for batch_results in _run_batches(batches, args.workers):
        results.extend(batch_results)

    sim_runner.write_csv(results, args.out)
    _replay_sample(seeds, args.sample)
    elapsed = time.perf_counter() - started

    summary = sim_runner.summarize(sim_runner.results_frame(results))
    print(summary.to_string(index=False))
    print(f"wrote {args.out} and {args.sample} in {elapsed:.0f}s")


if __name__ == "__main__":
    main()
