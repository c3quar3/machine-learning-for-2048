import os
import pprint
from pathlib import Path

import gymnasium as gym
import tianshou as ts
import torch
from tianshou.algorithm.modelfree.dqn import DiscreteQLearningPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.trainer import OffPolicyTrainerParams
from tianshou.utils import TensorboardLogger
from torch.utils.tensorboard import SummaryWriter

from net import Net
from utils import get_args, get_log_path, set_seed
from wrapper import main as get_envs


def _load_checkpoint(policy, checkpoint_path, device):
    payload = torch.load(checkpoint_path, map_location=device)
    metadata = {
        "best_eval_reward": float("-inf"),
        "epochs_without_improvement": 0,
        "start_epoch": 1,
        "best_checkpoint_path": None,
    }

    if isinstance(payload, dict) and "policy_state_dict" in payload:
        policy.load_state_dict(payload["policy_state_dict"])
        metadata["best_eval_reward"] = float(payload.get("best_eval_reward", float("-inf")))
        metadata["epochs_without_improvement"] = int(payload.get("epochs_without_improvement", 0))
        metadata["start_epoch"] = int(payload.get("epoch", 0)) + 1
        metadata["best_checkpoint_path"] = payload.get("best_checkpoint_path")
        return metadata

    if isinstance(payload, dict):
        raw_keys = list(payload.keys())

        # Tianshou 2.x policy checkpoint style: "policy.model.xxx"
        if raw_keys and any(key.startswith("policy.model.") for key in raw_keys):
            cleaned_state = {}
            for key, value in payload.items():
                if key.startswith("policy."):
                    cleaned_state[key.replace("policy.", "", 1)] = value
            policy.load_state_dict(cleaned_state, strict=False)
            return metadata

        # Pure model state dict style
        if raw_keys and all(
            key.startswith("model.") or key.startswith("optim") or key.startswith("_")
            for key in raw_keys
        ):
            policy.load_state_dict(payload, strict=False)
            return metadata

    policy.load_state_dict(payload, strict=False)
    return metadata


def train():
    args = get_args()
    set_seed(args.seed)

    train_envs = get_envs()
    test_envs = get_envs()

    action_space = gym.spaces.Discrete(4)
    net = Net(action_shape=action_space.n, device=args.device).to(args.device)

    optimizer = AdamOptimizerFactory(lr=args.lr)

    policy = DiscreteQLearningPolicy(
        model=net,
        action_space=action_space,
        eps_training=0.1,
        eps_inference=0.01,
    )

    algorithm = ts.algorithm.DQN(
        policy=policy,
        optim=optimizer,
        gamma=0.99,
        n_step_return_horizon=args.n_step,
        target_update_freq=args.target_update_freq,
        is_double=True,
    )

    buffer = VectorReplayBuffer(total_size=20000, buffer_num=len(train_envs))
    train_collector = Collector(algorithm, train_envs, buffer, exploration_noise=True)
    test_collector = Collector(algorithm, test_envs, exploration_noise=True)

    log_path = get_log_path(args)
    os.makedirs(log_path, exist_ok=True)
    writer = SummaryWriter(log_path)
    logger = TensorboardLogger(writer)
    log_path = Path(log_path)

    best_eval_reward = float("-inf")
    epochs_without_improvement = 0
    best_checkpoint_path = None
    start_epoch = 1

    if args.resume_path:
        ckpt_meta = _load_checkpoint(policy, args.resume_path, args.device)
        best_eval_reward = ckpt_meta["best_eval_reward"]
        epochs_without_improvement = ckpt_meta["epochs_without_improvement"]
        start_epoch = ckpt_meta["start_epoch"]
        best_checkpoint_path = ckpt_meta["best_checkpoint_path"]
        print(f"Resumed from checkpoint: {args.resume_path}")
        print(
            f"Resume state -> start_epoch={start_epoch}, best_eval_reward={best_eval_reward}, "
            f"epochs_without_improvement={epochs_without_improvement}"
        )

    def train_fn(epoch, env_step):
        del epoch
        policy.eps_training = max(0.05, 1.0 - env_step / 50000)

    def save_checkpoint_fn(epoch, env_step, gradient_step):
        del env_step, gradient_step
        if epoch % args.checkpoint_interval != 0:
            return None
        checkpoint_path = log_path / f"checkpoint_epoch_{epoch}.pth"
        state = {
            "epoch": epoch,
            "policy_state_dict": policy.state_dict(),
            "best_eval_reward": best_eval_reward,
            "epochs_without_improvement": epochs_without_improvement,
            "best_checkpoint_path": str(best_checkpoint_path) if best_checkpoint_path else None,
            "args": vars(args),
        }
        torch.save(state, checkpoint_path)
        return str(checkpoint_path)

    def save_best_fn(current_policy):
        nonlocal best_checkpoint_path
        best_checkpoint_path = log_path / "best_policy.pth"
        torch.save(current_policy.state_dict(), best_checkpoint_path)
        print(f"[best] Saved best policy to {best_checkpoint_path}")

    def stop_fn(mean_rewards):
        nonlocal best_eval_reward, epochs_without_improvement
        reward = float(mean_rewards)
        improved = reward > best_eval_reward + args.early_stop_min_delta

        if improved:
            best_eval_reward = reward
            epochs_without_improvement = 0
            status = "improved"
        else:
            epochs_without_improvement += 1
            status = "no-improve"

        print(
            "[eval] "
            f"mean_reward={reward:.3f}, best={best_eval_reward:.3f}, "
            f"patience={epochs_without_improvement}/{args.early_stop_patience} ({status})"
        )

        return epochs_without_improvement >= args.early_stop_patience

    print("Start training 2048 agent with latest Tianshou API")

    max_epochs = max(1, args.epoch - start_epoch + 1)

    trainer_params = OffPolicyTrainerParams(
        training_collector=train_collector,
        test_collector=test_collector,
        max_epochs=max_epochs,
        epoch_num_steps=2000,
        collection_step_num_env_steps=10,
        test_step_num_episodes=args.test_episodes,
        batch_size=args.batch_size,
        update_step_num_gradient_steps_per_sample=0.1,
        training_fn=train_fn,
        stop_fn=stop_fn,
        save_best_fn=save_best_fn,
        save_checkpoint_fn=save_checkpoint_fn,
        logger=logger,
    )

    result = algorithm.run_training(trainer_params)

    print("\nTraining result:")
    pprint.pprint(result)

    model_save_path = os.path.join(log_path, "policy.pth")
    torch.save(policy.state_dict(), model_save_path)
    print(f"Model saved to: {model_save_path}")
    print(
        "Final eval summary -> "
        f"best_eval_reward={best_eval_reward:.3f}, "
        f"epochs_without_improvement={epochs_without_improvement}, "
        f"best_checkpoint={best_checkpoint_path}"
    )


if __name__ == "__main__":
    train()
