# machine-learning-for-2048

A practical 2048 RL project with multiple training pipelines:
- DQN training (`train.py`)
- Behavior Cloning from Monte Carlo teacher (`train_bc.py`)
- DAgger imitation refinement (`train_dagger.py`)
- PPO fine-tuning from existing checkpoints (`train_ppo_finetune.py`)
- Evaluation tools (`eval_agents.py`)

## Project Structure

- `core_2048.py`: 2048 game core logic
- `env.py`: Gymnasium-compatible environment
- `net.py`: neural network model
- `train.py`: DQN training entry
- `train_bc.py`: BC training entry
- `train_dagger.py`: DAgger training entry
- `train_ppo_finetune.py`: PPO fine-tuning entry
- `eval_agents.py`: evaluate MC baseline or saved policies
- `run_until_beats_mc.py`: automated training loop against MC baseline

## Requirements

- Python 3.11 (recommended)
- GPU optional but strongly recommended for long runs

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1) Evaluate Monte Carlo baseline

```bash
python eval_agents.py --mode mc --episodes 20 --searches 4 --depth 4 --max-steps 3000
```

### 2) Train BC policy

```bash
python train_bc.py --device cuda --teacher-searches 24 --teacher-depth 10 --games 120 --epochs 18 --save-path log/bc/bc_policy.pth
```

### 3) Run DAgger

```bash
python train_dagger.py --device cuda --rounds 6 --games-per-round 35 --teacher-searches 28 --teacher-depth 10 --init-model log/bc/bc_policy.pth --save-path log/dagger/dagger_latest.pth --best-path log/dagger/dagger_best.pth
```

### 4) PPO fine-tuning

```bash
python train_ppo_finetune.py --device cuda --resume-path log/ppo/your_checkpoint.pth --target-mean-score 6000 --save-path log/ppo/target6000_latest.pth --best-path log/ppo/target6000_best.pth --checkpoint-dir log/ppo/target6000_ckpt
```

### 5) Evaluate a saved policy

```bash
python eval_agents.py --mode policy --model-path log/dagger/dagger_best.pth --episodes 40 --max-steps 3000 --device cuda --legal-mask
```

## Notes

- Checkpoints/logs are intentionally ignored by `.gitignore`.
- This repository is kept source-only for clean collaboration.
