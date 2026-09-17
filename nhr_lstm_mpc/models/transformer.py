import torch
import torch.nn as nn


class TransformerDynamicsModel(nn.Module):
    """Finite-history Transformer dynamics model for the sin/cos unicycle."""

    def __init__(self, x_dim, u_dim, history_steps, d_model=128, nhead=4, num_layers=2, dim_feedforward=256, dropout=0.0):
        super().__init__()
        self.x_dim = int(x_dim)
        self.u_dim = int(u_dim)
        self.history_steps = int(history_steps)
        if self.history_steps <= 0:
            raise ValueError("history_steps must be > 0")
        self.input_proj = nn.Linear(2 + self.u_dim, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.history_steps, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, self.x_dim))
        self.register_buffer("x_mean", torch.zeros(self.x_dim))
        self.register_buffer("x_std", torch.ones(self.x_dim))
        self.register_buffer("u_mean", torch.zeros(self.u_dim))
        self.register_buffer("u_std", torch.ones(self.u_dim))

    @torch.no_grad()
    def set_normalizers(self, x_mean, x_std, u_mean, u_std, min_std=1e-6):
        self.x_mean.copy_(torch.as_tensor(x_mean, dtype=self.x_mean.dtype, device=self.x_mean.device))
        self.x_std.copy_(torch.as_tensor(x_std, dtype=self.x_std.dtype, device=self.x_std.device).clamp_min(min_std))
        self.u_mean.copy_(torch.as_tensor(u_mean, dtype=self.u_mean.dtype, device=self.u_mean.device))
        self.u_std.copy_(torch.as_tensor(u_std, dtype=self.u_std.dtype, device=self.u_std.device).clamp_min(min_std))

    def normalize_input(self, u):
        return (u - self.u_mean) / self.u_std

    def normalize_state(self, x):
        return (x - self.x_mean) / self.x_std

    def forward_one_step(self, x_hist, u_hist, u_curr):
        single = x_hist.ndim == 2
        if single:
            x_hist, u_hist, u_curr = x_hist.unsqueeze(0), u_hist.unsqueeze(0), u_curr.unsqueeze(0)
        cs = (x_hist[..., 2:4] - self.x_mean[2:4]) / self.x_std[2:4]
        u_all = torch.cat((u_hist, u_curr.unsqueeze(1)), dim=1)
        tokens = torch.cat((cs, self.normalize_input(u_all)), dim=-1)
        h = self.encoder(self.input_proj(tokens) + self.pos_embedding[:, :tokens.shape[1]])
        delta = self.head(h[:, -1]) * self.x_std
        x_next = x_hist[:, -1] + delta
        norm = torch.sqrt(torch.clamp(x_next[..., 2] ** 2 + x_next[..., 3] ** 2, min=1e-12))
        projected_cs = x_next[..., 2:4] / norm.unsqueeze(-1)
        x_next = torch.cat((x_next[..., :2], projected_cs), dim=-1)
        return x_next[0] if single else x_next

    def rollout(self, x_hist, u_hist, u_roll):
        single = x_hist.ndim == 2
        if single:
            x_hist, u_hist, u_roll = x_hist.unsqueeze(0), u_hist.unsqueeze(0), u_roll.unsqueeze(0)
        xs, us, predictions = x_hist, u_hist, []
        for k in range(u_roll.shape[1]):
            x_next = self.forward_one_step(xs, us, u_roll[:, k])
            predictions.append(x_next)
            xs = torch.cat((xs[:, 1:], x_next.unsqueeze(1)), dim=1) if self.history_steps > 1 else x_next.unsqueeze(1)
            if self.history_steps > 1:
                us = torch.cat((us[:, 1:], u_roll[:, k:k + 1]), dim=1)
        out = torch.stack(predictions, dim=1)
        return out[0] if single else out
