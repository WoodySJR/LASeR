"""
Normalization, linear LR schedule, and log directory helpers for PPO.
Derived from https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail.
"""

import os
import shutil

import torch
import torch.nn as nn

from ppo.envs import VecNormalize


def get_render_func(venv):
    if hasattr(venv, "envs"):
        return venv.envs[0].render
    if hasattr(venv, "venv"):
        return get_render_func(venv.venv)
    if hasattr(venv, "env"):
        return get_render_func(venv.env)
    return None


def get_vec_normalize(venv):
    if isinstance(venv, VecNormalize):
        return venv
    if hasattr(venv, "venv"):
        return get_vec_normalize(venv.venv)
    return None


class AddBias(nn.Module):
    def __init__(self, bias):
        super(AddBias, self).__init__()
        self._bias = nn.Parameter(bias.unsqueeze(1))

    def forward(self, x):
        if x.dim() == 2:
            bias = self._bias.t().view(1, -1)
        else:
            bias = self._bias.t().view(1, -1, 1, 1)
        return x + bias


def update_linear_schedule(optimizer, epoch, total_num_epochs, initial_lr):
    """Decrease the optimizer learning rate linearly across updates."""
    lr = initial_lr - (initial_lr * (epoch / float(total_num_epochs)))
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


def init(module, weight_init, bias_init, gain=1):
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module


def cleanup_log_dir(log_dir):
    os.makedirs(log_dir, exist_ok=True)


def remove_temp_log_dir(log_dir):
    if log_dir and os.path.isdir(log_dir):
        shutil.rmtree(log_dir, ignore_errors=True)
