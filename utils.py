import argparse
import torch
import numpy as np
import random
from pathlib import Path
from datetime import datetime

def get_args():
    parser = argparse.ArgumentParser()
    # 基础参数
    parser.add_argument('--task', type=str,default="test")
    parser.add_argument('--seed', type=int, default=1626)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    
    # 训练参数
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epoch', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    
    # DQN 参数
    parser.add_argument('--n-step', type=int, default=3)
    parser.add_argument('--target-update-freq', type=int, default=320)
    
    # 路径参数 (用于断点续训)
    parser.add_argument('--resume-path', type=str, default=None) 
    
    return parser.parse_args()

def get_log_path(args):
    # 比如: log/2048-v0/2023-10-27_10-00-00
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = Path("log")/ args.task/ timestamp
    return path

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)