import argparse
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def run_cmd(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


def parse_mean(output):
    match = re.search(r"summary:\s+mean=([0-9]+(?:\.[0-9]+)?)", output)
    if not match:
        return None
    return float(match.group(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=1626)
    parser.add_argument("--mc-episodes", type=int, default=10)
    parser.add_argument("--mc-searches", type=int, default=4)
    parser.add_argument("--mc-depth", type=int, default=4)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-max-steps", type=int, default=3000)
    parser.add_argument("--max-rounds", type=int, default=9999)

    parser.add_argument("--bc-games", type=int, default=80)
    parser.add_argument("--bc-epochs", type=int, default=12)
    parser.add_argument("--bc-batch-size", type=int, default=256)
    parser.add_argument("--bc-lr", type=float, default=6e-4)

    parser.add_argument("--rollout-max-steps", type=int, default=1200)
    parser.add_argument("--teacher-searches", type=int, default=24)
    parser.add_argument("--teacher-depth", type=int, default=10)

    parser.add_argument("--dagger-rounds", type=int, default=4)
    parser.add_argument("--dagger-games-per-round", type=int, default=25)
    parser.add_argument("--dagger-epochs-per-round", type=int, default=4)
    parser.add_argument("--dagger-batch-size", type=int, default=256)
    parser.add_argument("--dagger-lr", type=float, default=4e-4)
    parser.add_argument("--dagger-beta-start", type=float, default=0.7)
    parser.add_argument("--dagger-beta-end", type=float, default=0.05)

    parser.add_argument("--disable-ppo", action="store_true")
    parser.add_argument("--ppo-total-updates", type=int, default=120)
    parser.add_argument("--ppo-steps-per-update", type=int, default=1024)
    parser.add_argument("--ppo-epochs", type=int, default=6)
    parser.add_argument("--ppo-minibatch-size", type=int, default=256)
    parser.add_argument("--ppo-actor-lr", type=float, default=3e-4)
    parser.add_argument("--ppo-critic-lr", type=float, default=5e-4)
    parser.add_argument("--ppo-entropy-coef", type=float, default=0.01)
    parser.add_argument("--ppo-eval-interval", type=int, default=10)

    parser.add_argument("--initial-best-model", type=str, default=None)
    parser.add_argument("--initial-best-mean", type=float, default=float("-inf"))
    args = parser.parse_args()

    log_file = Path("autotrain_until_beats_mc.log")
    with log_file.open("a", encoding="utf-8") as f:
        f.write(f"\n\n[{datetime.now()}] Start run_until_beats_mc (BC + DAgger + PPO)\n")

    mc_cmd = [
        args.python,
        "eval_agents.py",
        "--mode",
        "mc",
        "--episodes",
        str(args.mc_episodes),
        "--searches",
        str(args.mc_searches),
        "--depth",
        str(args.mc_depth),
        "--max-steps",
        str(args.eval_max_steps),
    ]
    code, out, err = run_cmd(mc_cmd)
    if code != 0:
        raise RuntimeError(f"Failed to evaluate MC baseline:\n{out}\n{err}")
    baseline_mean = parse_mean(out)
    if baseline_mean is None:
        raise RuntimeError(f"Cannot parse MC mean score from output:\n{out}")

    print(f"[target] MC baseline mean={baseline_mean:.3f}")
    with log_file.open("a", encoding="utf-8") as f:
        f.write(out + "\n")
        f.write(f"[target] MC baseline mean={baseline_mean:.3f}\n")

    best_model_path = Path(args.initial_best_model) if args.initial_best_model else None
    best_model_mean = float(args.initial_best_mean)

    for round_idx in range(1, args.max_rounds + 1):
        bc_model_path = Path(f"log/bc/auto_round_{round_idx}.pth")
        dagger_latest_path = Path(f"log/dagger/auto_round_{round_idx}_latest.pth")
        dagger_best_path = Path(f"log/dagger/auto_round_{round_idx}_best.pth")
        ppo_latest_path = Path(f"log/ppo/auto_round_{round_idx}_latest.pth")
        ppo_best_path = Path(f"log/ppo/auto_round_{round_idx}_best.pth")
        ppo_ckpt_dir = Path(f"log/ppo/checkpoints_round_{round_idx}")

        train_bc_cmd = [
            args.python,
            "train_bc.py",
            "--seed",
            str(args.seed + round_idx),
            "--device",
            args.device,
            "--teacher-searches",
            str(args.teacher_searches),
            "--teacher-depth",
            str(args.teacher_depth),
            "--games",
            str(args.bc_games),
            "--max-steps",
            str(args.rollout_max_steps),
            "--epochs",
            str(args.bc_epochs),
            "--batch-size",
            str(args.bc_batch_size),
            "--lr",
            str(args.bc_lr),
            "--save-path",
            str(bc_model_path),
        ]
        if best_model_path is not None:
            train_bc_cmd.extend(["--init-model", str(best_model_path)])

        print(
            f"[round {round_idx}] train BC teacher="
            f"{args.teacher_searches}x{args.teacher_depth}"
        )
        code, out, err = run_cmd(train_bc_cmd)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(
                f"\n[round {round_idx}] train BC teacher="
                f"{args.teacher_searches}x{args.teacher_depth}\n"
            )
            f.write(out + "\n")
            f.write(err + "\n")
        if code != 0:
            print(f"[round {round_idx}] BC training failed, continue next round")
            continue

        dagger_cmd = [
            args.python,
            "train_dagger.py",
            "--seed",
            str(args.seed + round_idx),
            "--device",
            args.device,
            "--rounds",
            str(args.dagger_rounds),
            "--games-per-round",
            str(args.dagger_games_per_round),
            "--max-steps",
            str(args.rollout_max_steps),
            "--beta-start",
            str(args.dagger_beta_start),
            "--beta-end",
            str(args.dagger_beta_end),
            "--teacher-searches",
            str(args.teacher_searches),
            "--teacher-depth",
            str(args.teacher_depth),
            "--batch-size",
            str(args.dagger_batch_size),
            "--epochs-per-round",
            str(args.dagger_epochs_per_round),
            "--lr",
            str(args.dagger_lr),
            "--eval-episodes",
            str(max(2, args.eval_episodes // 2)),
            "--init-model",
            str(bc_model_path),
            "--save-path",
            str(dagger_latest_path),
            "--best-path",
            str(dagger_best_path),
        ]
        print(
            f"[round {round_idx}] train DAgger rounds={args.dagger_rounds}, "
            f"games/round={args.dagger_games_per_round}"
        )
        code, out, err = run_cmd(dagger_cmd)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(
                f"\n[round {round_idx}] train DAgger rounds={args.dagger_rounds}, "
                f"games/round={args.dagger_games_per_round}\n"
            )
            f.write(out + "\n")
            f.write(err + "\n")
        if code != 0:
            print(f"[round {round_idx}] DAgger training failed, continue next round")
            continue

        dagger_init_path = dagger_best_path if dagger_best_path.exists() else dagger_latest_path
        model_path = dagger_init_path

        if not args.disable_ppo:
            ppo_cmd = [
                args.python,
                "train_ppo_finetune.py",
                "--seed",
                str(args.seed + round_idx),
                "--device",
                args.device,
                "--total-updates",
                str(args.ppo_total_updates),
                "--steps-per-update",
                str(args.ppo_steps_per_update),
                "--ppo-epochs",
                str(args.ppo_epochs),
                "--minibatch-size",
                str(args.ppo_minibatch_size),
                "--actor-lr",
                str(args.ppo_actor_lr),
                "--critic-lr",
                str(args.ppo_critic_lr),
                "--entropy-coef",
                str(args.ppo_entropy_coef),
                "--eval-interval",
                str(args.ppo_eval_interval),
                "--eval-episodes",
                str(max(4, args.eval_episodes // 2)),
                "--max-steps-per-episode",
                str(args.eval_max_steps),
                "--init-model",
                str(dagger_init_path),
                "--save-path",
                str(ppo_latest_path),
                "--best-path",
                str(ppo_best_path),
                "--checkpoint-dir",
                str(ppo_ckpt_dir),
            ]
            print(
                f"[round {round_idx}] train PPO updates={args.ppo_total_updates}, "
                f"steps/update={args.ppo_steps_per_update}"
            )
            code, out, err = run_cmd(ppo_cmd)
            with log_file.open("a", encoding="utf-8") as f:
                f.write(
                    f"\n[round {round_idx}] train PPO updates={args.ppo_total_updates}, "
                    f"steps/update={args.ppo_steps_per_update}\n"
                )
                f.write(out + "\n")
                f.write(err + "\n")
            if code != 0:
                print(f"[round {round_idx}] PPO training failed, fallback to DAgger model")
            else:
                model_path = ppo_best_path if ppo_best_path.exists() else ppo_latest_path

        eval_cmd = [
            args.python,
            "eval_agents.py",
            "--mode",
            "policy",
            "--model-path",
            str(model_path),
            "--episodes",
            str(args.eval_episodes),
            "--max-steps",
            str(args.eval_max_steps),
            "--device",
            args.device,
            "--legal-mask",
        ]
        code, out, err = run_cmd(eval_cmd)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(f"[round {round_idx}] eval\n")
            f.write(out + "\n")
            f.write(err + "\n")
        if code != 0:
            print(f"[round {round_idx}] evaluation failed, continue next round")
            continue

        mean_score = parse_mean(out)
        if mean_score is None:
            print(f"[round {round_idx}] cannot parse eval mean, continue")
            continue

        print(
            f"[round {round_idx}] model_mean={mean_score:.3f} "
            f"vs baseline={baseline_mean:.3f} ({model_path})"
        )
        if mean_score > best_model_mean:
            best_model_mean = mean_score
            best_model_path = model_path
            print(
                f"[round {round_idx}] new best model -> "
                f"{best_model_path} (mean={best_model_mean:.3f})"
            )
        if mean_score >= baseline_mean:
            print(f"[done] round={round_idx}, model={model_path}, mean={mean_score:.3f}")
            with log_file.open("a", encoding="utf-8") as f:
                f.write(
                    f"[done] round={round_idx}, model={model_path}, "
                    f"mean={mean_score:.3f}, baseline={baseline_mean:.3f}\n"
                )
            return

    print("[stop] reached max rounds without surpassing MC baseline")


if __name__ == "__main__":
    main()
