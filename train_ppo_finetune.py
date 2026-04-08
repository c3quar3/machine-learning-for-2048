import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from env import Game2048Env
from net import Net
from utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1626)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--total-updates", type=int, default=500)
    parser.add_argument("--steps-per-update", type=int, default=2048)
    parser.add_argument("--max-steps-per-episode", type=int, default=3000)

    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    parser.add_argument("--ppo-epochs", type=int, default=8)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--actor-lr", type=float, default=3e-4)
    parser.add_argument("--critic-lr", type=float, default=5e-4)

    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--target-mean-score", type=float, default=None)

    parser.add_argument("--init-model", type=str, default=None)
    parser.add_argument("--resume-path", type=str, default=None)
    parser.add_argument("--save-path", type=str, default="log/ppo/ppo_actor_latest.pth")
    parser.add_argument("--best-path", type=str, default="log/ppo/ppo_actor_best.pth")
    parser.add_argument("--checkpoint-dir", type=str, default="log/ppo/checkpoints")
    return parser.parse_args()


def valid_actions(game_core):
    actions = []
    for action in range(4):
        copied = copy.deepcopy(game_core)
        moved, _, _ = copied.step(action)
        if moved:
            actions.append(action)
    return actions


def build_mask(valid_actions_list, device):
    mask = torch.zeros(4, dtype=torch.bool, device=device)
    if valid_actions_list:
        mask[valid_actions_list] = True
    return mask


def masked_categorical(logits, mask):
    masked_logits = torch.where(mask, logits, torch.full_like(logits, -1e9))
    return Categorical(logits=masked_logits), masked_logits


def load_actor_weights(actor, path, device):
    if not path:
        return
    payload = torch.load(path, map_location=device)
    state = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key.startswith("model."):
                state[key.replace("model.", "", 1)] = value
            elif key.startswith("policy.model."):
                state[key.replace("policy.model.", "", 1)] = value
    if state:
        actor.load_state_dict(state, strict=False)
        print(f"[init] loaded actor weights from {path}")


def evaluate_policy(actor, device, episodes, max_steps):
    actor.eval()
    scores = []
    for _ in range(episodes):
        env = Game2048Env()
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done and steps < max_steps:
            candidates = valid_actions(env.game)
            if not candidates:
                break
            obs_t = torch.as_tensor(np.expand_dims(obs, 0), dtype=torch.long, device=device)
            with torch.no_grad():
                logits, _ = actor(obs_t)
            q = logits[0]
            action = max(candidates, key=lambda a: float(q[a].item()))
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        scores.append(env.game._score)
    mean_score = float(np.mean(scores))
    return mean_score, scores


def save_actor(actor, save_path):
    torch.save({"model." + k: v for k, v in actor.state_dict().items()}, save_path)


def save_checkpoint(path, actor, critic, actor_optim, critic_optim, update, best_mean):
    torch.save(
        {
            "update": update,
            "best_mean_score": best_mean,
            "actor_state_dict": actor.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "actor_optim_state_dict": actor_optim.state_dict(),
            "critic_optim_state_dict": critic_optim.state_dict(),
        },
        path,
    )


def maybe_resume(args, actor, critic, actor_optim, critic_optim, device):
    if not args.resume_path:
        return 1, float("-inf")
    payload = torch.load(args.resume_path, map_location=device)
    actor.load_state_dict(payload["actor_state_dict"])
    critic.load_state_dict(payload["critic_state_dict"])
    actor_optim.load_state_dict(payload["actor_optim_state_dict"])
    critic_optim.load_state_dict(payload["critic_optim_state_dict"])
    start_update = int(payload.get("update", 0)) + 1
    best_mean = float(payload.get("best_mean_score", float("-inf")))
    print(f"[resume] loaded checkpoint {args.resume_path}, start_update={start_update}")
    return start_update, best_mean


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    actor = Net(action_shape=4, device=args.device).to(device)
    critic = Net(action_shape=1, device=args.device).to(device)
    actor_optim = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_optim = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)

    load_actor_weights(actor, args.init_model, device)

    start_update, best_mean_score = maybe_resume(
        args=args,
        actor=actor,
        critic=critic,
        actor_optim=actor_optim,
        critic_optim=critic_optim,
        device=device,
    )

    save_path = Path(args.save_path)
    best_path = Path(args.best_path)
    ckpt_dir = Path(args.checkpoint_dir)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = Game2048Env()
    obs, _ = env.reset()
    episode_steps = 0

    for update in range(start_update, args.total_updates + 1):
        actor.train()
        critic.train()

        obs_buf = []
        act_buf = []
        old_logprob_buf = []
        rew_buf = []
        done_buf = []
        val_buf = []
        mask_buf = []

        episode_scores = []

        for _ in range(args.steps_per_update):
            candidates = valid_actions(env.game)
            if not candidates:
                candidates = [0]
            action_mask = build_mask(candidates, device)

            obs_t = torch.as_tensor(np.expand_dims(obs, 0), dtype=torch.long, device=device)
            with torch.no_grad():
                logits, _ = actor(obs_t)
                value_logits, _ = critic(obs_t)
                value = float(value_logits[0, 0].item())
                dist, _ = masked_categorical(logits[0], action_mask)
                action = int(dist.sample().item())
                logprob = float(dist.log_prob(torch.tensor(action, device=device)).item())

            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)

            obs_buf.append(obs.copy())
            act_buf.append(action)
            old_logprob_buf.append(logprob)
            rew_buf.append(float(reward))
            done_buf.append(done)
            val_buf.append(value)
            mask_buf.append(action_mask.detach().cpu().numpy().astype(np.int8))

            obs = next_obs
            episode_steps += 1

            if done or episode_steps >= args.max_steps_per_episode:
                episode_scores.append(env.game._score)
                obs, _ = env.reset()
                episode_steps = 0

        with torch.no_grad():
            bootstrap_obs = torch.as_tensor(np.expand_dims(obs, 0), dtype=torch.long, device=device)
            bootstrap_value_logits, _ = critic(bootstrap_obs)
            next_value = float(bootstrap_value_logits[0, 0].item())

        rewards = np.asarray(rew_buf, dtype=np.float32)
        dones = np.asarray(done_buf, dtype=np.float32)
        values = np.asarray(val_buf + [next_value], dtype=np.float32)

        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            non_terminal = 1.0 - dones[t]
            delta = rewards[t] + args.gamma * values[t + 1] * non_terminal - values[t]
            gae = delta + args.gamma * args.gae_lambda * non_terminal * gae
            advantages[t] = gae
        returns = advantages + values[:-1]

        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=device)
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std(unbiased=False) + 1e-8)

        obs_t = torch.as_tensor(np.asarray(obs_buf, dtype=np.int32), dtype=torch.long, device=device)
        act_t = torch.as_tensor(np.asarray(act_buf, dtype=np.int64), dtype=torch.long, device=device)
        old_logprob_t = torch.as_tensor(np.asarray(old_logprob_buf, dtype=np.float32), dtype=torch.float32, device=device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=device)
        mask_t = torch.as_tensor(np.asarray(mask_buf, dtype=np.int8), dtype=torch.bool, device=device)

        n = obs_t.size(0)
        ppo_loss_acc = 0.0
        value_loss_acc = 0.0
        entropy_acc = 0.0
        batch_count = 0

        for _epoch in range(args.ppo_epochs):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, args.minibatch_size):
                idx = perm[start : start + args.minibatch_size]

                logits, _ = actor(obs_t[idx])
                value_pred_logits, _ = critic(obs_t[idx])
                value_pred = value_pred_logits[:, 0]

                dist, _ = masked_categorical(logits, mask_t[idx])
                new_logprob = dist.log_prob(act_t[idx])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logprob - old_logprob_t[idx])
                adv_batch = advantages_t[idx]
                surr1 = ratio * adv_batch
                surr2 = torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef) * adv_batch
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(value_pred, ret_t[idx])

                total_loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy

                actor_optim.zero_grad()
                critic_optim.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), args.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
                actor_optim.step()
                critic_optim.step()

                ppo_loss_acc += float(policy_loss.item())
                value_loss_acc += float(value_loss.item())
                entropy_acc += float(entropy.item())
                batch_count += 1

        avg_policy_loss = ppo_loss_acc / max(batch_count, 1)
        avg_value_loss = value_loss_acc / max(batch_count, 1)
        avg_entropy = entropy_acc / max(batch_count, 1)
        mean_rollout_score = float(np.mean(episode_scores)) if episode_scores else 0.0

        print(
            f"[update {update}] rollout_episodes={len(episode_scores)}, "
            f"rollout_mean_score={mean_rollout_score:.2f}, "
            f"policy_loss={avg_policy_loss:.4f}, value_loss={avg_value_loss:.4f}, entropy={avg_entropy:.4f}"
        )

        save_actor(actor, save_path)
        ckpt_path = ckpt_dir / f"checkpoint_update_{update}.pth"
        save_checkpoint(
            path=ckpt_path,
            actor=actor,
            critic=critic,
            actor_optim=actor_optim,
            critic_optim=critic_optim,
            update=update,
            best_mean=best_mean_score,
        )

        if update % args.eval_interval == 0 or update == args.total_updates:
            eval_mean, eval_scores = evaluate_policy(
                actor=actor,
                device=device,
                episodes=args.eval_episodes,
                max_steps=args.max_steps_per_episode,
            )
            print(
                f"[eval {update}] episodes={args.eval_episodes}, "
                f"mean_score={eval_mean:.2f}, scores={eval_scores}"
            )

            if eval_mean > best_mean_score:
                best_mean_score = eval_mean
                save_actor(actor, best_path)
                print(f"[save] new best -> {best_path} (mean={best_mean_score:.2f})")

            if args.target_mean_score is not None and eval_mean >= args.target_mean_score:
                print(
                    f"[stop] target reached at update={update}, "
                    f"eval_mean={eval_mean:.2f} >= {args.target_mean_score:.2f}"
                )
                break

    print(f"[done] best_mean_score={best_mean_score:.2f}")


if __name__ == "__main__":
    main()
