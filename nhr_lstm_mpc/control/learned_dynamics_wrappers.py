import torch
import torch.nn as nn

from nhr_lstm_mpc.models.history_mlp import HistoryMLPModel
from nhr_lstm_mpc.models.lstm import LSTMDynamicsModel


class HistoryAugmentedDynamics(nn.Module):
    def __init__(self, checkpoint_path, device="cpu"):
        super().__init__()
        checkpoint = torch.load(checkpoint_path, map_location=device)
        config = checkpoint["config"]

        self.base_model = HistoryMLPModel(
            x_dim=config["x_dim"],
            u_dim=config["u_dim"],
            history_steps=config["history_steps"],
            hidden_dims=config["hidden_dims"],
        )
        self.base_model.load_state_dict(checkpoint["model_state"])
        self.base_model.eval()
        for parameter in self.base_model.parameters():
            parameter.requires_grad = False

        self.x_dim = config["x_dim"]
        self.u_dim = config["u_dim"]
        self.history_steps = config["history_steps"]
        self.history_u_steps = max(self.history_steps - 1, 0)
        self.z_dim = self.history_steps * self.x_dim + self.history_u_steps * self.u_dim
        self.current_state_start = (self.history_steps - 1) * self.x_dim
        self.current_state_end = self.current_state_start + self.x_dim

    def split_augmented_state(self, z):
        batch_size = z.shape[0]
        state_width = self.history_steps * self.x_dim
        x_hist = z[:, :state_width].reshape(batch_size, self.history_steps, self.x_dim)

        if self.history_u_steps > 0:
            u_hist = z[:, state_width:].reshape(batch_size, self.history_u_steps, self.u_dim)
        else:
            u_hist = z.new_zeros((batch_size, 0, self.u_dim))
        return x_hist, u_hist

    def join_augmented_state(self, x_hist, u_hist):
        parts = [x_hist.reshape(x_hist.shape[0], -1)]
        if self.history_u_steps > 0:
            parts.append(u_hist.reshape(u_hist.shape[0], -1))
        return torch.cat(parts, dim=-1)

    def forward(self, xu):
        z = xu[:, :self.z_dim]
        u_curr = xu[:, self.z_dim:]
        x_hist, u_hist = self.split_augmented_state(z)

        x_next = self.base_model.forward_one_step(x_hist, u_hist, u_curr)

        if self.history_steps > 1:
            x_hist_next = torch.cat((x_hist[:, 1:], x_next.unsqueeze(1)), dim=1)
        else:
            x_hist_next = x_next.unsqueeze(1)

        if self.history_u_steps > 0:
            if self.history_u_steps > 1:
                u_hist_next = torch.cat((u_hist[:, 1:], u_curr.unsqueeze(1)), dim=1)
            else:
                u_hist_next = u_curr.unsqueeze(1)
        else:
            u_hist_next = u_hist

        return self.join_augmented_state(x_hist_next, u_hist_next)


class LSTMAugmentedDynamics(nn.Module):
    def __init__(self, checkpoint_path, device="cpu"):
        super().__init__()
        checkpoint = torch.load(checkpoint_path, map_location=device)
        config = checkpoint["config"]

        self.base_model = LSTMDynamicsModel(
            x_dim=config["x_dim"],
            u_dim=config["u_dim"],
            hidden_dim=config["hidden_dim"],
            head_hidden_dims=config["head_hidden_dims"],
        )
        self.base_model.load_state_dict(checkpoint["model_state"])
        self.base_model.eval()
        for parameter in self.base_model.parameters():
            parameter.requires_grad = False

        self.x_dim = config["x_dim"]
        self.u_dim = config["u_dim"]
        self.hidden_dim = config["hidden_dim"]
        self.warmup_steps = config["warmup_steps"]
        self.z_dim = self.x_dim + 2 * self.hidden_dim
        self.current_state_start = 0
        self.current_state_end = self.x_dim

    def split_augmented_state(self, z):
        x = z[:, :self.x_dim]
        h = z[:, self.x_dim:self.x_dim + self.hidden_dim]
        c = z[:, self.x_dim + self.hidden_dim:]
        return x, h, c

    def forward(self, xu):
        z = xu[:, :self.z_dim]
        u = xu[:, self.z_dim:]
        x, h, c = self.split_augmented_state(z)
        x_next, h_next, c_next = self.base_model.recurrent_step(x, u, h, c)
        return torch.cat((x_next, h_next, c_next), dim=-1)
