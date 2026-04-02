import os
import time
from pathlib import Path

import tianshou as ts
import torch
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy

from env import Game2048Env
from net import Net


def find_latest_model(base_dir="log"):
    candidates = list(Path(base_dir).glob("**/*.pth"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def play():
    device = "cpu"
    action_names = {0: "Up", 1: "Right", 2: "Down", 3: "Left"}

    model_path = find_latest_model()
    if model_path is None:
        print("No model (*.pth) found under log/. Please run train.py first.")
        return

    print(f"Using model: {model_path}")

    env = Game2048Env()
    net = Net(action_shape=env.action_space.n, device=device).to(device)
    policy = DiscreteQLearningPolicy(
        model=net,
        action_space=env.action_space,
        eps_training=0.0,
        eps_inference=0.0,
    )

    state_dict = torch.load(model_path, map_location=device)
    policy.load_state_dict(state_dict)
    policy.eval()

    obs, info = env.reset()
    done = False
    step_count = 0

    clear_screen()
    print("Game start")
    env.render()
    time.sleep(0.5)

    while not done:
        batch = ts.data.Batch(obs=[obs], info=[info])
        with torch.no_grad():
            result = policy(batch)
            action = int(result.act[0])

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step_count += 1

        clear_screen()
        print(f"Step: {step_count} | Action: {action_names[action]} | Reward: {reward}")
        env.render()
        time.sleep(0.1)

    print(f"Final score: {env.game._score}, survived steps: {step_count}")


if __name__ == "__main__":
    play()

