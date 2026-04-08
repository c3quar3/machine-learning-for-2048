import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from baseline import get_best_action_monte_carlo
from env import Game2048Env
from net import Net
from utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1626)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--teacher-searches", type=int, default=6)
    parser.add_argument("--teacher-depth", type=int, default=6)
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save-path", type=str, default="log/bc/bc_policy.pth")
    parser.add_argument("--init-model", type=str, default=None)
    return parser.parse_args()


def collect_dataset(games, max_steps, teacher_searches, teacher_depth):
    states = []
    actions = []
    for game_idx in range(games):
        env = Game2048Env()
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done and steps < max_steps:
            action = get_best_action_monte_carlo(
                env.game,
                searches_per_move=teacher_searches,
                search_depth=teacher_depth,
            )
            states.append(obs.copy())
            actions.append(action)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        print(f"[collect] game={game_idx + 1}/{games}, steps={steps}, score={env.game._score}")
    return np.asarray(states, dtype=np.int32), np.asarray(actions, dtype=np.int64)


def main():
    args = parse_args()
    set_seed(args.seed)

    print("Collecting imitation dataset from Monte Carlo teacher...")
    states, actions = collect_dataset(
        games=args.games,
        max_steps=args.max_steps,
        teacher_searches=args.teacher_searches,
        teacher_depth=args.teacher_depth,
    )
    print(f"[collect] dataset_size={len(states)}")

    device = torch.device(args.device)
    model = Net(action_shape=4, device=args.device).to(device)
    if args.init_model:
        init_payload = torch.load(args.init_model, map_location=device)
        init_state = {}
        if isinstance(init_payload, dict):
            for key, value in init_payload.items():
                if key.startswith("model."):
                    init_state[key.replace("model.", "", 1)] = value
        model.load_state_dict(init_state, strict=False)
        print(f"[init] loaded initial model from {args.init_model}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    x = torch.as_tensor(states, dtype=torch.long, device=device)
    y = torch.as_tensor(actions, dtype=torch.long, device=device)

    model.train()
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(x.size(0), device=device)
        total_loss = 0.0
        total_correct = 0
        for i in range(0, x.size(0), args.batch_size):
            idx = perm[i : i + args.batch_size]
            logits, _ = model(x[idx])
            loss = F.cross_entropy(logits, y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * idx.numel()
            total_correct += int((logits.argmax(dim=1) == y[idx]).sum().item())
        avg_loss = total_loss / x.size(0)
        acc = total_correct / x.size(0)
        print(f"[train] epoch={epoch}, loss={avg_loss:.4f}, acc={acc:.4f}")

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model." + k: v for k, v in model.state_dict().items()}, save_path)
    print(f"Saved BC model to: {save_path}")


if __name__ == "__main__":
    main()
