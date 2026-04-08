import argparse
import copy
import statistics

import numpy as np
import torch
import tianshou as ts
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy

from baseline import get_best_action_monte_carlo
from env import Game2048Env
from net import Net


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["mc", "policy"], required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--searches", type=int, default=4)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--legal-mask", action="store_true")
    return parser.parse_args()


def load_policy(model_path, device):
    env = Game2048Env()
    net = Net(action_shape=env.action_space.n, device=device).to(device)
    policy = DiscreteQLearningPolicy(
        model=net,
        action_space=env.action_space,
        eps_training=0.0,
        eps_inference=0.0,
    )
    payload = torch.load(model_path, map_location=device)
    if isinstance(payload, dict) and any(k.startswith("policy.model.") for k in payload.keys()):
        stripped = {k.replace("policy.", "", 1): v for k, v in payload.items() if k.startswith("policy.")}
        policy.load_state_dict(stripped, strict=False)
    else:
        policy.load_state_dict(payload, strict=False)
    policy.eval()
    return policy


def evaluate_mc(episodes, max_steps, searches, depth):
    scores = []
    for ep in range(episodes):
        env = Game2048Env()
        env.reset()
        done = False
        steps = 0
        while not done and steps < max_steps:
            action = get_best_action_monte_carlo(
                env.game, searches_per_move=searches, search_depth=depth
            )
            _, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        scores.append(env.game._score)
        print(f"ep={ep + 1}, score={env.game._score}, steps={steps}, done={done}")
    return scores


def evaluate_policy(episodes, max_steps, model_path, device):
    policy = load_policy(model_path, device)

    def valid_actions(game):
        actions = []
        for action in range(4):
            copied = copy.deepcopy(game)
            moved, _, _ = copied.step(action)
            if moved:
                actions.append(action)
        return actions

    scores = []
    for ep in range(episodes):
        env = Game2048Env()
        obs, info = env.reset()
        done = False
        steps = 0
        while not done and steps < max_steps:
            batch = ts.data.Batch(obs=[obs], info=[info])
            with torch.no_grad():
                action = int(policy(batch).act[0])
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        scores.append(env.game._score)
        print(f"ep={ep + 1}, score={env.game._score}, steps={steps}, done={done}")
    return scores


def main():
    args = parse_args()
    if args.mode == "mc":
        scores = evaluate_mc(
            episodes=args.episodes,
            max_steps=args.max_steps,
            searches=args.searches,
            depth=args.depth,
        )
    else:
        if not args.model_path:
            raise ValueError("--model-path is required for mode=policy")
        if not args.legal_mask:
            scores = evaluate_policy(
                episodes=args.episodes,
                max_steps=args.max_steps,
                model_path=args.model_path,
                device=args.device,
            )
        else:
            policy = load_policy(args.model_path, args.device)
            scores = []

            def valid_actions(game):
                actions = []
                for action in range(4):
                    copied = copy.deepcopy(game)
                    moved, _, _ = copied.step(action)
                    if moved:
                        actions.append(action)
                return actions

            for ep in range(args.episodes):
                env = Game2048Env()
                obs, _ = env.reset()
                done = False
                steps = 0
                while not done and steps < args.max_steps:
                    candidates = valid_actions(env.game)
                    if not candidates:
                        break
                    obs_tensor = torch.as_tensor(np.expand_dims(obs, 0), dtype=torch.long, device=args.device)
                    with torch.no_grad():
                        logits, _ = policy.model(obs_tensor)
                    q = logits[0].detach().cpu().numpy()
                    action = max(candidates, key=lambda x: q[x])
                    obs, _, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    steps += 1
                scores.append(env.game._score)
                print(f"ep={ep + 1}, score={env.game._score}, steps={steps}, done={done}")

    print(
        "summary:",
        f"mean={statistics.mean(scores):.3f}",
        f"min={min(scores)}",
        f"max={max(scores)}",
        f"scores={scores}",
    )


if __name__ == "__main__":
    main()
