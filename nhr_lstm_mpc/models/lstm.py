import torch
import torch.nn as nn


class HeadMLP(nn.Module):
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


class LSTMDynamicsModel(nn.Module):
    def __init__(self, x_dim, u_dim, hidden_dim, head_hidden_dims=()):
        super().__init__()
        self.x_dim = int(x_dim)
        self.u_dim = int(u_dim)
        self.hidden_dim = int(hidden_dim)

        # ユニサイクルの動力学は位置不変: Δx は (c, s, v, ω) のみに依存し
        # 絶対座標 (x, y) に依存しない。ゲート入力に方向 (cos, sin) のみ使う。
        self.cs_dim = 2  # orientation only: (cos θ, sin θ)
        gate_input_dim = self.cs_dim + self.u_dim + self.hidden_dim
        self.gates = nn.Linear(gate_input_dim, 4 * self.hidden_dim)

        # スキップコネクション: ヘッドに h_next だけでなく (cs, u) も直接入力する。
        # Markov系では h が情報を持たない場合でも (cs, u) から正確に Δx を予測できる。
        # h はその補正（過去の文脈）を担う。
        head_input_dim = self.hidden_dim + self.cs_dim + self.u_dim
        self.head = HeadMLP(head_input_dim, list(head_hidden_dims), self.x_dim)

        self.register_buffer("x_mean", torch.zeros(self.x_dim))
        self.register_buffer("x_std", torch.ones(self.x_dim))
        self.register_buffer("u_mean", torch.zeros(self.u_dim))
        self.register_buffer("u_std", torch.ones(self.u_dim))
        # delta_std: 状態変化量 Δx の標準偏差 (絶対座標の std ではなくステップサイズのスケール)
        # set_normalizers で x_std とは別に設定する。未設定時は x_std にフォールバック。
        self.register_buffer("delta_std", torch.ones(self.x_dim))

    @torch.no_grad()
    def set_normalizers(self, x_mean, x_std, u_mean, u_std, delta_std=None, min_std=1e-6):
        self.x_mean.copy_(torch.as_tensor(x_mean, dtype=self.x_mean.dtype, device=self.x_mean.device))
        self.x_std.copy_(torch.as_tensor(x_std, dtype=self.x_std.dtype, device=self.x_std.device).clamp_min(min_std))
        self.u_mean.copy_(torch.as_tensor(u_mean, dtype=self.u_mean.dtype, device=self.u_mean.device))
        self.u_std.copy_(torch.as_tensor(u_std, dtype=self.u_std.dtype, device=self.u_std.device).clamp_min(min_std))
        if delta_std is not None:
            self.delta_std.copy_(
                torch.as_tensor(delta_std, dtype=self.delta_std.dtype, device=self.delta_std.device).clamp_min(min_std)
            )
        else:
            # フォールバック: 状態変化は状態の 1/10 スケール程度と仮定
            self.delta_std.copy_(self.x_std * 0.1)

    def normalize_state(self, x):
        return (x - self.x_mean) / self.x_std

    def denormalize_state(self, x_norm):
        return x_norm * self.x_std + self.x_mean

    def normalize_input(self, u):
        return (u - self.u_mean) / self.u_std

    def _project_orientation(self, x):
        if self.x_dim < 4:
            return x

        # 注意: x_out[..., 2] = ... のような in-place 代入にしないこと.
        # L4CasADi はヤコビアンを make_fx(functionalize(vmap(jacrev(model)))) でトレースするが,
        # in-place のスライス代入があると forward 値は正しいままヤコビアンだけが壊れる
        # (learned acados MPC が誤った勾配で最適化して破綻する).
        cs = x[..., 2:4]
        norm = torch.sqrt(torch.clamp((cs * cs).sum(dim=-1, keepdim=True), min=1e-12))
        return torch.cat((x[..., :2], cs / norm, x[..., 4:]), dim=-1)

    def init_hidden(self, batch_size, device=None, dtype=None):
        param = next(self.parameters())
        device = param.device if device is None else device
        dtype = param.dtype if dtype is None else dtype
        h = torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
        c = torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
        return h, c

    def recurrent_step(self, x, u, h, c):
        # ゲートには方向 (cos θ, sin θ) と制御入力のみ使用 (位置不変性を担保)
        cs = x[..., 2:4]
        cs_norm = (cs - self.x_mean[2:4]) / self.x_std[2:4]
        u_norm = self.normalize_input(u)
        gate_input = torch.cat((cs_norm, u_norm, h), dim=-1)
        i_gate, f_gate, g_gate, o_gate = self.gates(gate_input).chunk(4, dim=-1)

        i_gate = torch.sigmoid(i_gate)
        f_gate = torch.sigmoid(f_gate)
        g_gate = torch.tanh(g_gate)
        o_gate = torch.sigmoid(o_gate)

        c_next = f_gate * c + i_gate * g_gate
        h_next = o_gate * torch.tanh(c_next)

        # スキップコネクション: (cs_norm, u_norm) を直接ヘッドに渡す。
        # Markov系では h の寄与がゼロでも (cs, u) から Δx を正確に予測できる。
        # h は長期文脈の補正項として機能する。
        head_input = torch.cat((h_next, cs_norm, u_norm), dim=-1)
        delta_x_norm = self.head(head_input)
        # delta_std: 状態変化量のスケール (絶対座標の std より小さい)
        delta_x = delta_x_norm * self.delta_std
        x_next = x + delta_x
        x_next = self._project_orientation(x_next)
        return x_next, h_next, c_next

    def warmup(self, x_warm, u_warm, h=None, c=None):
        single = x_warm.ndim == 2
        if single:
            x_warm = x_warm.unsqueeze(0)
            u_warm = u_warm.unsqueeze(0)

        batch_size = x_warm.shape[0]
        if h is None or c is None:
            h, c = self.init_hidden(batch_size, device=x_warm.device, dtype=x_warm.dtype)

        for step in range(x_warm.shape[1]):
            _, h, c = self.recurrent_step(x_warm[:, step], u_warm[:, step], h, c)

        if single:
            return h[0], c[0]
        return h, c

    def rollout_from_state(self, x0, u_roll, h, c):
        single = x0.ndim == 1
        if single:
            x0 = x0.unsqueeze(0)
            u_roll = u_roll.unsqueeze(0)
            h = h.unsqueeze(0)
            c = c.unsqueeze(0)

        x_curr = x0
        predictions = []
        for step in range(u_roll.shape[1]):
            x_curr, h, c = self.recurrent_step(x_curr, u_roll[:, step], h, c)
            predictions.append(x_curr)

        x_pred = torch.stack(predictions, dim=1)
        if single:
            return x_pred[0], h[0], c[0]
        return x_pred, h, c

    def rollout_from_warmup(self, x_warm, u_warm, x0, u_roll):
        h, c = self.warmup(x_warm, u_warm)
        return self.rollout_from_state(x0, u_roll, h, c)
