import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class NHRDataset(Dataset):
    def __init__(self, csv_file):
        data = pd.read_csv(csv_file, skipinitialspace=True)
        data.columns = data.columns.str.strip()
        self.X = torch.tensor(data.iloc[:, :5].values, dtype=torch.float32)  # [x, y, theta, v, omega]
        self.Y = torch.tensor(data.iloc[:, 5:].values, dtype=torch.float32)  # [x_next, y_next, theta_next]

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, index):
        return self.X[index], self.Y[index]
    

class NHRDatasetSinCos(Dataset):
    def __init__(self, csv_file):
        data = pd.read_csv(csv_file, skipinitialspace=True)
        data.columns = data.columns.str.strip()
        self.X = torch.tensor(data.iloc[:, :6].values, dtype=torch.float32)  # [x, y, c, s, v, omega]
        self.Y = torch.tensor(data.iloc[:, 6:].values, dtype=torch.float32)  # [x_next, y_next, c_next, s_next]

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, index):
        return self.X[index], self.Y[index]
    

class NHRTransitionDataset(Dataset):
    def __init__(self, csv_file):
        data = pd.read_csv(csv_file, skipinitialspace=True)
        data.columns = data.columns.str.strip()
        self.X = torch.tensor(data.iloc[:, :4].values, dtype=torch.float32)  # [x, y, c, s]
        self.U = torch.tensor(data.iloc[:, 4:6].values, dtype=torch.float32)  # [v, omega]
        self.Y = torch.tensor(data.iloc[:, 6:].values, dtype=torch.float32)  # [x_next, y_next, c_next, s_next]

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, index):
        return self.X[index], self.U[index], self.Y[index]


def load_sincos_trajectories(csv_file, atol=1e-6):
    data = pd.read_csv(csv_file, skipinitialspace=True)
    data.columns = data.columns.str.strip()

    x_curr = torch.tensor(data[["x", "y", "c", "s"]].to_numpy(), dtype=torch.float32)
    u_curr = torch.tensor(data[["v", "omega"]].to_numpy(), dtype=torch.float32)
    x_next = torch.tensor(data[["x_next", "y_next", "c_next", "s_next"]].to_numpy(), dtype=torch.float32)

    if len(x_curr) == 0:
        return []

    continuity = torch.all(torch.isclose(x_next[:-1], x_curr[1:], atol=atol, rtol=0.0), dim=1)
    break_indices = torch.nonzero(~continuity, as_tuple=False).flatten().tolist()

    trajectories = []
    start = 0
    for break_idx in break_indices + [len(x_curr) - 1]:
        end = break_idx + 1
        x_traj = torch.cat((x_curr[start:start + 1], x_next[start:end]), dim=0)
        u_traj = u_curr[start:end]
        trajectories.append((x_traj, u_traj))
        start = end

    return trajectories


class NHRRolloutDataset(Dataset):
    def __init__(self, trajectories, rollout_steps):
        self.trajectories = trajectories
        self.rollout_steps = int(rollout_steps)
        self.samples = []

        for traj_idx, (x_traj, u_traj) in enumerate(self.trajectories):
            num_steps = u_traj.shape[0]
            if num_steps < self.rollout_steps:
                continue
            for start in range(num_steps - self.rollout_steps + 1):
                self.samples.append((traj_idx, start))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        traj_idx, start = self.samples[index]
        x_traj, u_traj = self.trajectories[traj_idx]
        x_seq = x_traj[start:start + self.rollout_steps + 1]
        u_seq = u_traj[start:start + self.rollout_steps]
        return x_seq, u_seq


class LSTMWarmupDataset(Dataset):
    """
    Warm-up 区間の実測系列から recurrent state を初期化し、
    その後の rollout 区間を学習するための dataset.

    Returned shapes:
        x_warm:   (W, 4)
        u_warm:   (W, 2)
        x0:       (4,)
        u_roll:   (H, 2)
        x_target: (H, 4)
    """

    def __init__(self, trajectories, warmup_steps, rollout_steps, stride=1):
        self.trajectories = trajectories
        self.warmup_steps = int(warmup_steps)
        self.rollout_steps = int(rollout_steps)
        self.stride = int(stride)
        self.samples = []

        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")
        if self.rollout_steps <= 0:
            raise ValueError("rollout_steps must be > 0")
        if self.stride <= 0:
            raise ValueError("stride must be > 0")

        required_steps = self.warmup_steps + self.rollout_steps
        for traj_idx, (_, u_traj) in enumerate(self.trajectories):
            num_steps = u_traj.shape[0]
            if num_steps < required_steps:
                continue

            max_start = num_steps - required_steps
            for start in range(0, max_start + 1, self.stride):
                self.samples.append((traj_idx, start))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        traj_idx, start = self.samples[index]
        x_traj, u_traj = self.trajectories[traj_idx]

        warm_end = start + self.warmup_steps
        roll_end = warm_end + self.rollout_steps

        x_warm = x_traj[start:warm_end]
        u_warm = u_traj[start:warm_end]
        x0 = x_traj[warm_end]
        u_roll = u_traj[warm_end:roll_end]
        x_target = x_traj[warm_end + 1:roll_end + 1]

        return {
            "x_warm": x_warm,
            "u_warm": u_warm,
            "x0": x0,
            "u_roll": u_roll,
            "x_target": x_target,
            "traj_idx": traj_idx,
            "start": start,
        }


class HistoryWindowDataset(Dataset):
    """
    有限履歴を明示的に拡張状態として扱うモデル向け dataset.

    Returned shapes:
        x_hist:   (L, 4)
        u_hist:   (L - 1, 2)
        u_roll:   (H, 2)
        x_target: (H, 4)
    """

    def __init__(self, trajectories, history_steps, rollout_steps, stride=1):
        self.trajectories = trajectories
        self.history_steps = int(history_steps)
        self.rollout_steps = int(rollout_steps)
        self.stride = int(stride)
        self.samples = []

        if self.history_steps <= 0:
            raise ValueError("history_steps must be > 0")
        if self.rollout_steps <= 0:
            raise ValueError("rollout_steps must be > 0")
        if self.stride <= 0:
            raise ValueError("stride must be > 0")

        required_steps = (self.history_steps - 1) + self.rollout_steps
        for traj_idx, (_, u_traj) in enumerate(self.trajectories):
            num_steps = u_traj.shape[0]
            if num_steps < required_steps:
                continue

            max_start = num_steps - required_steps
            for start in range(0, max_start + 1, self.stride):
                self.samples.append((traj_idx, start))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        traj_idx, start = self.samples[index]
        x_traj, u_traj = self.trajectories[traj_idx]

        hist_end = start + self.history_steps
        roll_start = hist_end - 1
        roll_end = roll_start + self.rollout_steps

        x_hist = x_traj[start:hist_end]
        u_hist = u_traj[start:roll_start]
        u_roll = u_traj[roll_start:roll_end]
        x_target = x_traj[hist_end:hist_end + self.rollout_steps]

        return {
            "x_hist": x_hist,
            "u_hist": u_hist,
            "u_roll": u_roll,
            "x_target": x_target,
            "traj_idx": traj_idx,
            "start": start,
        }
