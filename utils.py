import argparse
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--task", type=str, default="test")
    parser.add_argument("--seed", type=int, default=1626)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)

    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--target-update-freq", type=int, default=320)
    parser.add_argument("--resume-path", type=str, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=12)
    parser.add_argument("--early-stop-min-delta", type=float, default=1.0)
    parser.add_argument("--checkpoint-interval", type=int, default=5)
    parser.add_argument("--test-episodes", type=int, default=10)

    return parser.parse_args()


def get_log_path(args):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path("log") / args.task / timestamp


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

