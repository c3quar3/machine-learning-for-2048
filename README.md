# 2048 Reinforcement Learning (Tianshou + PyTorch)

This project trains a DQN agent to play 2048 using a custom Gymnasium environment and Tianshou.

## Features

- Custom `Game2048Env` environment (`gymnasium.Env`)
- DQN training with Tianshou (Double DQN enabled)
- Checkpoint resume support
- Early stopping based on evaluation reward
- Periodic checkpoint saving
- Best model saving
- CLI playback for trained model
- Monte Carlo baseline player for comparison

## Project Structure

```text
.
|- core_2048.py        # 2048 game core logic
|- env.py              # Gymnasium environment wrapper
|- net.py              # Q-network
|- wrapper.py          # Vectorized env factory
|- train.py            # DQN training entry
|- play.py             # Inference / play demo
|- baseline.py         # Monte Carlo baseline
|- utils.py            # CLI args, seed, log path
|- requirements.txt
|- requirements-lock.txt
```

## Requirements

Use either flexible versions or locked versions.

```powershell
python -m pip install -r requirements.txt
```

or

```powershell
python -m pip install -r requirements-lock.txt
```

## Train

```powershell
python train.py --task test --epoch 100
```

### Common Training Args

- `--device`: `cpu` or `cuda`
- `--batch-size`: batch size
- `--lr`: learning rate
- `--n-step`: n-step return horizon
- `--target-update-freq`: target network update frequency
- `--test-episodes`: evaluation episodes per epoch

### Checkpoint / Resume / Early Stop

- `--resume-path`: path to checkpoint (`.pth`)
- `--checkpoint-interval`: save checkpoint every N epochs
- `--early-stop-patience`: stop after N non-improving evals
- `--early-stop-min-delta`: minimum reward improvement to reset patience

Example:

```powershell
python train.py `
  --epoch 100 `
  --checkpoint-interval 5 `
  --early-stop-patience 10 `
  --early-stop-min-delta 0.5
```

Resume example:

```powershell
python train.py --resume-path log/test/<timestamp>/checkpoint_epoch_20.pth --epoch 100
```

## Play with Trained Model

The script auto-loads the latest `.pth` model under `log/`.

```powershell
python play.py
```

## Monte Carlo Baseline

```powershell
python baseline.py
```

## Output Artifacts

Training logs and models are saved under:

```text
log/<task>/<timestamp>/
```

Typical files:

- `policy.pth` (final model)
- `best_policy.pth` (best eval model)
- `checkpoint_epoch_*.pth` (periodic checkpoints)
- TensorBoard event files

## TensorBoard

```powershell
tensorboard --logdir log
```

## Notes

- `resume-path` restores policy weights and early-stop metadata.
- Replay buffer and optimizer internals are not restored in the current implementation.
