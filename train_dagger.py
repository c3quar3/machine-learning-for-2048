import argparse
import copy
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
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--games-per-round", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--beta-start", type=float, default=1.0)
    parser.add_argument("--beta-end", type=float, default=0.05)
    parser.add_argument("--teacher-searches", type=int, default=12)
    parser.add_argument("--teacher-depth", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs-per-round", type=int, default=6)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--save-path", type=str, default="log/dagger/dagger_policy.pth")
    parser.add_argument("--best-path", type=str, default="log/dagger/dagger_best_policy.pth")
    parser.add_argument("--init-model", type=str, default=None)
    return parser.parse_args()


def linear_beta(round_index, total_rounds, beta_start, beta_end):
    if total_rounds <= 1:
        return beta_end
    ratio = (round_index - 1) / (total_rounds - 1)
    return beta_start + (beta_end - beta_start) * ratio


def valid_actions(game_core):
    actions = []
    for action in range(4):
        copied = copy.deepcopy(game_core)
        moved, _, _ = copied.step(action)
        if moved:
            actions.append(action)
    return actions


def policy_action(model, obs_np, game_core, device):
    candidates = valid_actions(game_core)
    if not candidates:
        return 0
    obs_tensor = torch.as_tensor(np.expand_dims(obs_np, 0), dtype=torch.long, device=device)
    with torch.no_grad():
        logits, _ = model(obs_tensor)
    q_values = logits[0].detach().cpu().numpy()
    return max(candidates, key=lambda action: q_values[action])


def teacher_action(game_core, teacher_searches, teacher_depth):
    return get_best_action_monte_carlo(
        game_core,
        searches_per_move=teacher_searches,
        search_depth=teacher_depth,
    )


def collect_round_dataset(
    model,
    games,
    max_steps,
    beta,
    teacher_searches,
    teacher_depth,
    device,
):
    states = []
    labels = []
    episode_scores = []
    model.eval()

    for game_idx in range(games):
        env = Game2048Env()
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done and steps < max_steps:
            teacher_a = teacher_action(env.game, teacher_searches, teacher_depth)
            states.append(obs.copy())
            labels.append(teacher_a)

            if np.random.random() < beta:
                exec_action = teacher_a
            else:
                exec_action = policy_action(model, obs, env.game, device)

            obs, _, terminated, truncated, _ = env.step(exec_action)
            done = terminated or truncated
            steps += 1

        episode_scores.append(env.game._score)
        print(
            f"[collect] game={game_idx + 1}/{games}, steps={steps}, "
            f"score={env.game._score}, beta={beta:.3f}"
        )

    return (
        np.asarray(states, dtype=np.int32),
        np.asarray(labels, dtype=np.int64),
        episode_scores,
    )


def train_supervised(model, optimizer, states, labels, batch_size, epochs, device):
    x = torch.as_tensor(states, dtype=torch.long, device=device)
    y = torch.as_tensor(labels, dtype=torch.long, device=device)
    model.train()

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(x.size(0), device=device)
        total_loss = 0.0
        total_correct = 0
        for start in range(0, x.size(0), batch_size):
            idx = perm[start : start + batch_size]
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


def evaluate_policy(model, episodes, max_steps, device):
    model.eval()
    scores = []
    for ep in range(episodes):
        env = Game2048Env()
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done and steps < max_steps:
            action = policy_action(model, obs, env.game, device)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        scores.append(env.game._score)
    mean_score = float(np.mean(scores))
    print(f"[eval] episodes={episodes}, mean_score={mean_score:.2f}, scores={scores}")
    return mean_score


def maybe_load_init_model(model, init_model_path, device):
    if not init_model_path:
        return
    payload = torch.load(init_model_path, map_location=device)
    init_state = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key.startswith("model."):
                init_state[key.replace("model.", "", 1)] = value
            else:
                init_state[key] = value
        model.load_state_dict(init_state, strict=False)
        print(f"[init] loaded initial weights from {init_model_path}")


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    model = Net(action_shape=4, device=args.device).to(device)
    maybe_load_init_model(model, args.init_model, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    all_states = np.zeros((0, 4, 4), dtype=np.int32)
    all_labels = np.zeros((0,), dtype=np.int64)

    best_mean_score = float("-inf")
    save_path = Path(args.save_path)
    best_path = Path(args.best_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_path.parent.mkdir(parents=True, exist_ok=True)

    for round_idx in range(1, args.rounds + 1):
        beta = linear_beta(round_idx, args.rounds, args.beta_start, args.beta_end)
        print(f"\n[round] {round_idx}/{args.rounds}, beta={beta:.3f}")

        new_states, new_labels, rollout_scores = collect_round_dataset(
            model=model,
            games=args.games_per_round,
            max_steps=args.max_steps,
            beta=beta,
            teacher_searches=args.teacher_searches,
            teacher_depth=args.teacher_depth,
            device=device,
        )
        all_states = np.concatenate([all_states, new_states], axis=0)
        all_labels = np.concatenate([all_labels, new_labels], axis=0)
        print(
            f"[dataset] added={len(new_states)}, total={len(all_states)}, "
            f"round_rollout_mean={float(np.mean(rollout_scores)):.2f}"
        )

        train_supervised(
            model=model,
            optimizer=optimizer,
            states=all_states,
            labels=all_labels,
            batch_size=args.batch_size,
            epochs=args.epochs_per_round,
            device=device,
        )

        mean_score = evaluate_policy(
            model=model,
            episodes=args.eval_episodes,
            max_steps=args.max_steps,
            device=device,
        )

        torch.save({"model." + k: v for k, v in model.state_dict().items()}, save_path)
        print(f"[save] latest model -> {save_path}")

        if mean_score > best_mean_score:
            best_mean_score = mean_score
            torch.save({"model." + k: v for k, v in model.state_dict().items()}, best_path)
            print(f"[save] best model -> {best_path} (mean={best_mean_score:.2f})")

    print(f"\n[done] best_mean_score={best_mean_score:.2f}")


if __name__ == "__main__":
    main()
