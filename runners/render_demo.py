import argparse
import functools
import pathlib

from nblib import animate
from swarm import dqn, hexgrid, strategies, world_config

_MAX_FRAMES = 50


def _record(seed: int, weights: pathlib.Path | None) -> list[animate.Frame]:
    settings = world_config.WorldConfig()
    grid = hexgrid.HexGrid(settings.grid_radius)
    if weights:
        build_strategy = functools.partial(dqn.DQNPolicy, weights, grid.size)
    else:
        build_strategy = functools.partial(
            strategies.RandomWalk, grid, settings.view_radius
        )
    return animate.record_episode(settings, grid, build_strategy, seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--weights", type=pathlib.Path, default=None)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    arguments = parser.parse_args()

    if arguments.weights:
        name = dqn.DQNPolicy.name
    else:
        name = strategies.RandomWalk.name
    out_path = arguments.out or pathlib.Path(f"visualizations/{name}.gif")

    frames = _record(arguments.seed, arguments.weights)
    stride = max(1, len(frames) // _MAX_FRAMES)
    anim = animate.animate_episode(
        frames, stride=stride, title=name.replace("_", " ")
    )
    saved_path = animate.save_gif(anim, out_path)
    size_kb = saved_path.stat().st_size / 1024

    check_path = pathlib.Path("visualizations/hex_grid_check.png")
    animate.render_frame(frames[len(frames) // 2]).savefig(check_path, dpi=150)

    print(f"frames={len(frames)}")
    print(f"path={saved_path}")
    print(f"size_kb={size_kb:.1f}")
    print(f"check_image={check_path}")


if __name__ == "__main__":
    main()
