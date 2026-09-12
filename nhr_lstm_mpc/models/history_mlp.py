import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim):
        super().__init__()

        layers = []
        in_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class HistoryMLPModel(nn.Module):
    def __init__(self, x_dim, u_dim, history_steps, hidden_dims):
        super().__init__()
        self.x_dim = int(x_dim)
        self.u_dim = int(u_dim)
        self.history_steps = int(history_steps)

        if self.history_steps <= 0:
            raise ValueError("history_steps must be > 0")

        # ユニサイクルの動力学は位置不変: 特徴量に絶対座標 (x, y) を含めない。
        # 方向 (cos θ, sin θ) と制御履歴のみを使用し、残差 Δx を予測する。
        self.cs_dim = 2  # orientation only: (cos θ, sin θ)
        input_dim = self.history_steps * self.cs_dim + self.history_u_steps * self.u_dim + self.u_dim
        self.mlp = MLP(input_dim, list(hidden_dims), self.x_dim)

        self.register_buffer("x_mean", torch.zeros(self.x_dim))
        self.register_buffer("x_std", torch.ones(self.x_dim))
        self.register_buffer("u_mean", torch.zeros(self.u_dim))
        self.register_buffer("u_std", torch.ones(self.u_dim))

    @property
    def history_u_steps(self):
        return max(self.history_steps - 1, 0)

    @torch.no_grad()
    def set_normalizers(self, x_mean, x_std, u_mean, u_std, min_std=1e-6):
        self.x_mean.copy_(torch.as_tensor(x_mean, dtype=self.x_mean.dtype, device=self.x_mean.device))
        self.x_std.copy_(torch.as_tensor(x_std, dtype=self.x_std.dtype, device=self.x_std.device).clamp_min(min_std))
        self.u_mean.copy_(torch.as_tensor(u_mean, dtype=self.u_mean.dtype, device=self.u_mean.device))
        self.u_std.copy_(torch.as_tensor(u_std, dtype=self.u_std.dtype, device=self.u_std.device).clamp_min(min_std))

    def normalize_state(self, x):
        return (x - self.x_mean) / self.x_std

    def denormalize_state(self, x_norm):
        return x_norm * self.x_std + self.x_mean

    def normalize_input(self, u):
        return (u - self.u_mean) / self.u_std

    def build_features(self, x_hist, u_hist, u_curr):
        # 方向 (cos θ, sin θ) のみを特徴量に使用: 絶対座標 (x, y) は除外
        cs_hist = x_hist[..., 2:4]
        cs_hist_norm = (cs_hist - self.x_mean[2:4]) / self.x_std[2:4]
        u_curr_norm = self.normalize_input(u_curr)

        features = [cs_hist_norm.reshape(cs_hist_norm.shape[0], -1)]
        if self.history_u_steps > 0:
            u_hist_norm = self.normalize_input(u_hist)
            features.append(u_hist_norm.reshape(u_hist_norm.shape[0], -1))
        features.append(u_curr_norm)
        return torch.cat(features, dim=-1)

    def forward_one_step(self, x_hist, u_hist, u_curr):
        single = x_hist.ndim == 2
        if single:
            x_hist = x_hist.unsqueeze(0)
            u_hist = u_hist.unsqueeze(0)
            u_curr = u_curr.unsqueeze(0)

        x_curr = x_hist[:, -1]  # 最新の状態

        features = self.build_features(x_hist, u_hist, u_curr)
        # 残差予測: MLP は正規化された Δx を出力し、現在状態に加算する
        # 位置不変な特徴量から予測するため、Δx も位置不変になる
        delta_x_norm = self.mlp(features)
        delta_x = delta_x_norm * self.x_std
        x_next = x_curr + delta_x

        if single:
            return x_next[0]
        return x_next

    def rollout(self, x_hist, u_hist, u_roll):
        single = x_hist.ndim == 2
        if single:
            x_hist = x_hist.unsqueeze(0)
            u_hist = u_hist.unsqueeze(0)
            u_roll = u_roll.unsqueeze(0)

        x_hist_curr = x_hist.clone()
        u_hist_curr = u_hist.clone()
        predictions = []

        for step in range(u_roll.shape[1]):
            u_curr = u_roll[:, step]
            x_next = self.forward_one_step(x_hist_curr, u_hist_curr, u_curr)
            predictions.append(x_next)

            if self.history_steps > 1:
                x_hist_curr = torch.cat((x_hist_curr[:, 1:], x_next.unsqueeze(1)), dim=1)
            else:
                x_hist_curr = x_next.unsqueeze(1)

            if self.history_u_steps > 0:
                if self.history_u_steps > 1:
                    u_hist_curr = torch.cat((u_hist_curr[:, 1:], u_curr.unsqueeze(1)), dim=1)
                else:
                    u_hist_curr = u_curr.unsqueeze(1)

        x_pred = torch.stack(predictions, dim=1)
        if single:
            return x_pred[0]
        return x_pred
