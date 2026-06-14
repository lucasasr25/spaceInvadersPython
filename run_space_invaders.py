import argparse
from pathlib import Path
from time import sleep

import ale_py
import gymnasium as gym


ENV_ID = "ALE/SpaceInvaders-v5"
FRAME_PATH = Path("space_invaders_1978_frame.ppm")


def save_ppm(path: Path, frame) -> None:
    height, width, channels = frame.shape
    if channels != 3:
        raise ValueError(f"Expected an RGB frame, got shape {frame.shape}")

    with path.open("wb") as file:
        file.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        file.write(frame.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Atari 2600 Space Invaders (1978) through ale-py."
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1978)
    parser.add_argument(
        "--human",
        action="store_true",
        help="Open a visible game window instead of only saving a frame.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1 / 60,
        help="Seconds to wait between steps when --human is enabled.",
    )
    args = parser.parse_args()

    gym.register_envs(ale_py)

    render_mode = "human" if args.human else "rgb_array"
    env = gym.make(ENV_ID, render_mode=render_mode)
    observation, info = env.reset(seed=args.seed)
    first_frame = None if args.human else env.render()

    total_reward = 0.0
    terminated = False
    truncated = False
    steps_run = 0

    for _ in range(args.steps):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps_run += 1

        if args.human:
            sleep(args.delay)

        if terminated or truncated:
            break

    if first_frame is not None:
        save_ppm(FRAME_PATH, first_frame)

    print(f"Environment: {ENV_ID}")
    print("Game: Space Invaders, Atari 2600 release based on the 1978 arcade game")
    print(f"Action space: {env.action_space}")
    print(f"Observation shape: {observation.shape}")
    print(f"Steps run: {steps_run}")
    print(f"Total reward: {total_reward}")
    print(f"Terminated: {terminated}")
    print(f"Truncated: {truncated}")
    if first_frame is not None:
        print(f"Saved first rendered frame: {FRAME_PATH}")

    env.close()


if __name__ == "__main__":
    main()
