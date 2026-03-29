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
