import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_trajectories(trajectories, train_ratio=0.8, seed=0):
    if len(trajectories) < 2:
        raise ValueError("Need at least 2 trajectories to split train/val sets.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(trajectories))

    n_train = max(1, int(len(trajectories) * train_ratio))
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    if len(val_indices) == 0:
        val_indices = train_indices[-1:]
        train_indices = train_indices[:-1]

    train_trajectories = [trajectories[idx] for idx in train_indices]
    val_trajectories = [trajectories[idx] for idx in val_indices]
    return train_trajectories, val_trajectories


def compute_state_input_normalizers(trajectories, min_std=1e-6):
    all_states = torch.cat([x_traj for x_traj, _ in trajectories], dim=0)
    all_inputs = torch.cat([u_traj for _, u_traj in trajectories], dim=0)

    x_mean = all_states.mean(dim=0)
    x_std = all_states.std(dim=0).clamp_min(min_std)
    u_mean = all_inputs.mean(dim=0)
    u_std = all_inputs.std(dim=0).clamp_min(min_std)
    return x_mean, x_std, u_mean, u_std


def compute_delta_std(trajectories, min_std=1e-6):
    """
    状態変化量 Δx = x_{t+1} - x_t の標準偏差を計算する。
    絶対座標の std (x_std) と違い、ステップサイズのスケールを反映する。
    delta_std は x_std より 1-2 桁小さくなる。
    """
    all_deltas = []
    for x_traj, _ in trajectories:
        if x_traj.shape[0] < 2:
            continue
        delta = x_traj[1:] - x_traj[:-1]
        all_deltas.append(delta)
    if len(all_deltas) == 0:
        raise ValueError("No trajectory pairs found.")
    all_deltas = torch.cat(all_deltas, dim=0)
    return all_deltas.std(dim=0).clamp_min(min_std)


def batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def compute_xy_rmse(x_pred, x_target):
    return torch.sqrt(torch.mean(torch.sum((x_pred[..., :2] - x_target[..., :2]) ** 2, dim=-1)))
