import time

import numpy as np
import torch

from nhr_lstm_mpc.predictors.history import HistoryPredictor
from nhr_lstm_mpc.predictors.lstm import LSTMPredictor
from nhr_lstm_mpc.predictors.transformer import TransformerPredictor


def _quadratic_stage_cost(error, weight):
    return torch.einsum("bti,ij,btj->bt", error, weight, error).sum(dim=1)


def _quadratic_terminal_cost(error, weight):
    return torch.einsum("bi,ij,bj->b", error, weight, error)


def _clip_controls(u, u_min, u_max):
    return torch.minimum(torch.maximum(u, u_min), u_max)


class _BaseLearnedMPPI:
    def __init__(
        self,
        horizon,
        Q,
        R,
        Qf,
        u_min,
        u_max,
        num_samples=None,
        num_iterations=None,
        temperature=None,
        noise_sigma=None,
        u_init=None,
        gamma=0.0,
        seed=0,
        device="cpu",
    ):
        self.horizon = int(horizon)
        self.device = torch.device(device)
        self.gamma = float(gamma)
        if np.isclose(self.gamma, 1.0):
            self.mode = "theory"
        elif np.isclose(self.gamma, 0.0):
            self.mode = "naive"
        else:
            raise ValueError("gamma must be 0.0 (naive) or 1.0 (theory)")

        self.u_min_np = np.asarray(u_min, dtype=np.float32).reshape(-1)
        self.u_max_np = np.asarray(u_max, dtype=np.float32).reshape(-1)
        self.u_dim = int(self.u_min_np.shape[0])

        default_num_samples = 2000 if self.mode == "theory" else 2048
        default_num_iterations = 6 if self.mode == "theory" else 8
        default_temperature = 1.0 if self.mode == "theory" else 1.5
        self.num_samples = max(int(default_num_samples if num_samples is None else num_samples), 2)
        self.num_iterations = max(int(default_num_iterations if num_iterations is None else num_iterations), 1)
        self.temperature = max(float(default_temperature if temperature is None else temperature), 1e-6)

        if noise_sigma is None:
            if self.u_dim == 2:
                if self.mode == "theory":
                    noise_sigma = np.array([0.12, 0.45], dtype=np.float32)
                else:
                    noise_sigma = np.array([0.08, 0.30], dtype=np.float32)
            else:
                scale = 0.10 if self.mode == "theory" else 0.08
                noise_sigma = scale * (self.u_max_np - self.u_min_np)
        noise_sigma = np.asarray(noise_sigma, dtype=np.float32)
        if noise_sigma.ndim == 0:
            noise_sigma = np.full(self.u_dim, float(noise_sigma), dtype=np.float32)
        self.noise_sigma_np = np.broadcast_to(noise_sigma, (self.u_dim,)).copy()

        if u_init is None:
            if self.u_dim == 2:
                u_init = np.array([0.20, 0.0], dtype=np.float32)
            else:
                u_init = np.zeros(self.u_dim, dtype=np.float32)
        u_init = np.asarray(u_init, dtype=np.float32)
        if u_init.ndim == 0:
            u_init = np.full(self.u_dim, float(u_init), dtype=np.float32)
        self.u_init_np = np.broadcast_to(u_init, (self.u_dim,)).copy()

        self.Q_t = torch.as_tensor(Q, dtype=torch.float32, device=self.device)
        self.R_t = torch.as_tensor(R, dtype=torch.float32, device=self.device)
        self.Qf_t = torch.as_tensor(Qf, dtype=torch.float32, device=self.device)
        self.u_min_t = torch.as_tensor(self.u_min_np, dtype=torch.float32, device=self.device).view(1, 1, -1)
        self.u_max_t = torch.as_tensor(self.u_max_np, dtype=torch.float32, device=self.device).view(1, 1, -1)
        self.noise_sigma_t = torch.as_tensor(self.noise_sigma_np, dtype=torch.float32, device=self.device).view(1, 1, -1)
        self.u_init_t = torch.as_tensor(self.u_init_np, dtype=torch.float32, device=self.device).view(1, -1)
        self.inv_sigma_sq_t = 1.0 / (self.noise_sigma_t ** 2 + 1e-8)

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.u_nominal = None

    def reset(self):
        self.u_nominal = None

    def _ensure_nominal(self):
        if self.u_nominal is not None and tuple(self.u_nominal.shape) == (self.horizon, self.u_dim):
            return
        nominal = self.u_init_t.expand(self.horizon, -1).clone()
        self.u_nominal = _clip_controls(nominal.unsqueeze(0), self.u_min_t, self.u_max_t)[0]

    def _sample_noise(self):
        return torch.randn(
            self.num_samples,
            self.horizon,
            self.u_dim,
            generator=self.generator,
            device=self.device,
            dtype=torch.float32,
        ) * self.noise_sigma_t

    def _compute_state_tracking_cost(self, x_pred, x_ref_t):
        stage_err = x_pred - x_ref_t[1:].unsqueeze(0)
        stage_cost = _quadratic_stage_cost(stage_err, self.Q_t)
        terminal_err = x_pred[:, -1] - x_ref_t[-1]
        terminal_cost = _quadratic_terminal_cost(terminal_err, self.Qf_t)
        return stage_cost + terminal_cost

    def _optimize(self, rollout_fn, x_ref_window, u_ref_window, name):
        """
        u_ref_window: (H, u_dim) の入力目標. 入力コストは u - u_ref_window で評価する.
        参照入力を使わない場合は呼び出し側でゼロ配列を渡す (acados MPC と同じ扱い).
        """
        x_ref_t = torch.as_tensor(
            np.asarray(x_ref_window, dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        u_target_t = torch.as_tensor(
            np.asarray(u_ref_window, dtype=np.float32).reshape(self.horizon, self.u_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self._ensure_nominal()
        nominal = self.u_nominal.clone()

        tic = time.perf_counter()
        with torch.no_grad():
            for _ in range(self.num_iterations):
                noise = self._sample_noise()
                u_samples = _clip_controls(nominal.unsqueeze(0) + noise, self.u_min_t, self.u_max_t)
                # clip 後に実際に加わった摂動. コスト評価と nominal 更新の両方でこれを使う.
                perturbation = u_samples - nominal.unsqueeze(0)
                x_pred = rollout_fn(u_samples)
                tracking_cost = self._compute_state_tracking_cost(x_pred, x_ref_t)

                if self.mode == "theory":
                    # Williams 型 MPPI (加法 Gaussian 入力ノイズ, Sigma = diag(noise_sigma^2)).
                    # 受動分布 N(u_target, Sigma) に対する尤度比から, サンプルコストは
                    #   S = (状態コスト) + lambda * sum_t (u_nom_t - u_target_t)^T Sigma^{-1} eps_t
                    # となる. 1/2 lambda (u_nom - u_target)^T Sigma^{-1} (u_nom - u_target) は
                    # サンプル間で定数なので softmax で消え, 加える必要はない.
                    # (これは R_theory = lambda Sigma^{-1} の入力コストを nominal に課すことと等価で,
                    #  ユーザー指定の R は使わない.)
                    #
                    # hard clip によりサンプリング分布は切断 Gaussian になるため, eps には
                    # clip 後の実効摂動を使う実用的な近似としている.
                    control_cost = self.temperature * (
                        (nominal - u_target_t).unsqueeze(0) * self.inv_sigma_sq_t * perturbation
                    ).sum(dim=(1, 2))
                else:
                    control_cost = _quadratic_stage_cost(u_samples - u_target_t.unsqueeze(0), self.R_t)
                adjusted_costs = tracking_cost + control_cost
                update_noise = perturbation

                finite_mask = torch.isfinite(x_pred).all(dim=2).all(dim=1) & torch.isfinite(adjusted_costs)
                large_cost = torch.full_like(adjusted_costs, 1.0e12)
                adjusted_costs = torch.where(finite_mask, adjusted_costs, large_cost)
                beta = torch.min(adjusted_costs)
                weights = torch.softmax(-(adjusted_costs - beta) / self.temperature, dim=0)
                update = torch.sum(weights[:, None, None] * update_noise, dim=0)
                nominal = _clip_controls(nominal.unsqueeze(0) + update.unsqueeze(0), self.u_min_t, self.u_max_t)[0]

            x_opt = rollout_fn(nominal.unsqueeze(0))[0]

        solve_time = time.perf_counter() - tic
        u_opt = nominal.detach().cpu().numpy().astype(np.float64)
        x_opt = x_opt.detach().cpu().numpy().astype(np.float64)
        self.u_nominal = torch.cat((nominal[1:], nominal[-1:]), dim=0).detach().clone()
        status = "success" if np.isfinite(x_opt).all() and np.isfinite(u_opt).all() else "nonfinite"

        return {
            "status": status,
            "u0": u_opt[0],
            "u_opt": u_opt,
            "x_opt": x_opt,
            "solve_time": solve_time,
            "name": name,
        }


class BaselineMPPIController(_BaseLearnedMPPI):
    def __init__(
        self,
        dt,
        horizon,
        Q,
        R,
        Qf,
        u_min,
        u_max,
        num_samples=None,
        num_iterations=None,
        temperature=None,
        noise_sigma=None,
        u_init=None,
        gamma=0.0,
        seed=0,
        device="cpu",
        eps=1e-3,
    ):
        super().__init__(
            horizon=horizon,
            Q=Q,
            R=R,
            Qf=Qf,
            u_min=u_min,
            u_max=u_max,
            num_samples=num_samples,
            num_iterations=num_iterations,
            temperature=temperature,
            noise_sigma=noise_sigma,
            u_init=u_init,
            gamma=gamma,
            seed=seed,
            device=device,
        )
        self.dt = float(dt)
        self.eps = float(eps)

    def _rollout_samples(self, x0, u_samples):
        """
        Exact batched rollout for the sin/cos unicycle model.
        This avoids the Python loop over the horizon and maps much better to GPU execution.
        """
        x_pos0 = x0[0]
        y_pos0 = x0[1]
        c0 = x0[2]
        s0 = x0[3]

        v = u_samples[:, :, 0]
        omega = u_samples[:, :, 1]
        z = omega * self.dt

        theta_before = torch.cumsum(z, dim=1) - z
        c_before = c0 * torch.cos(theta_before) - s0 * torch.sin(theta_before)
        s_before = s0 * torch.cos(theta_before) + c0 * torch.sin(theta_before)

        sinc_z = torch.sinc(z / np.pi)
        cosc_z = torch.where(
            torch.abs(z) < self.eps,
            0.5 * z - (z ** 3) / 24.0,
            (1.0 - torch.cos(z)) / z,
        )

        dx = v * self.dt * (sinc_z * c_before - cosc_z * s_before)
        dy = v * self.dt * (sinc_z * s_before + cosc_z * c_before)

        x_pos = x_pos0 + torch.cumsum(dx, dim=1)
        y_pos = y_pos0 + torch.cumsum(dy, dim=1)

        theta_after = theta_before + z
        c_after = c0 * torch.cos(theta_after) - s0 * torch.sin(theta_after)
        s_after = s0 * torch.cos(theta_after) + c0 * torch.sin(theta_after)

        return torch.stack((x_pos, y_pos, c_after, s_after), dim=2)

    def solve(self, x0, x_ref_window, u_ref_window):
        x0 = torch.as_tensor(x0, dtype=torch.float32, device=self.device)

        def rollout_fn(u_samples):
            return self._rollout_samples(x0, u_samples)

        return self._optimize(
            rollout_fn=rollout_fn,
            x_ref_window=x_ref_window,
            u_ref_window=u_ref_window,
            name="baseline_mppi",
        )


class HistoryMPPIController(_BaseLearnedMPPI):
    def __init__(
        self,
        checkpoint_path,
        horizon,
        Q,
        R,
        Qf,
        u_min,
        u_max,
        num_samples=None,
        num_iterations=None,
        temperature=None,
        noise_sigma=None,
        u_init=None,
        gamma=0.0,
        seed=0,
        device="cpu",
    ):
        super().__init__(
            horizon=horizon,
            Q=Q,
            R=R,
            Qf=Qf,
            u_min=u_min,
            u_max=u_max,
            num_samples=num_samples,
            num_iterations=num_iterations,
            temperature=temperature,
            noise_sigma=noise_sigma,
            u_init=u_init,
            gamma=gamma,
            seed=seed,
            device=device,
        )
        self.predictor = HistoryPredictor(checkpoint_path, device=device)
        self.model = self.predictor.model
        self.model.eval()

    def solve(self, x_hist, u_hist, x_ref_window, u_ref_window):
        x_hist = torch.as_tensor(x_hist, dtype=torch.float32, device=self.device)
        u_hist = torch.as_tensor(u_hist, dtype=torch.float32, device=self.device)

        def rollout_fn(u_samples):
            batch_size = u_samples.shape[0]
            x_hist_batch = x_hist.unsqueeze(0).expand(batch_size, -1, -1)
            u_hist_batch = u_hist.unsqueeze(0).expand(batch_size, -1, -1)
            return self.model.rollout(x_hist_batch, u_hist_batch, u_samples)

        return self._optimize(
            rollout_fn=rollout_fn,
            x_ref_window=x_ref_window,
            u_ref_window=u_ref_window,
            name="history_mlp_mppi",
        )


class LSTMMPPIController(_BaseLearnedMPPI):
    def __init__(
        self,
        checkpoint_path,
        horizon,
        Q,
        R,
        Qf,
        u_min,
        u_max,
        num_samples=None,
        num_iterations=None,
        temperature=None,
        noise_sigma=None,
        u_init=None,
        gamma=0.0,
        seed=0,
        device="cpu",
    ):
        super().__init__(
            horizon=horizon,
            Q=Q,
            R=R,
            Qf=Qf,
            u_min=u_min,
            u_max=u_max,
            num_samples=num_samples,
            num_iterations=num_iterations,
            temperature=temperature,
            noise_sigma=noise_sigma,
            u_init=u_init,
            gamma=gamma,
            seed=seed,
            device=device,
        )
        self.predictor = LSTMPredictor(checkpoint_path, device=device)
        self.model = self.predictor.model
        self.model.eval()

    def solve(self, x0, h0, c0, x_ref_window, u_ref_window):
        x0 = torch.as_tensor(x0, dtype=torch.float32, device=self.device)
        h0 = torch.as_tensor(h0, dtype=torch.float32, device=self.device)
        c0 = torch.as_tensor(c0, dtype=torch.float32, device=self.device)

        def rollout_fn(u_samples):
            batch_size = u_samples.shape[0]
            x0_batch = x0.unsqueeze(0).expand(batch_size, -1)
            h0_batch = h0.unsqueeze(0).expand(batch_size, -1)
            c0_batch = c0.unsqueeze(0).expand(batch_size, -1)
            x_pred, _, _ = self.model.rollout_from_state(x0_batch, u_samples, h0_batch, c0_batch)
            return x_pred

        return self._optimize(
            rollout_fn=rollout_fn,
            x_ref_window=x_ref_window,
            u_ref_window=u_ref_window,
            name="lstm_mppi",
        )


class TransformerMPPIController(_BaseLearnedMPPI):
    def __init__(self, checkpoint_path, **kwargs):
        super().__init__(**kwargs)
        self.predictor = TransformerPredictor(checkpoint_path, device=self.device)
        self.model = self.predictor.model
        self.model.eval()

    def solve(self, x_hist, u_hist, x_ref_window, u_ref_window):
        x_hist = torch.as_tensor(x_hist, dtype=torch.float32, device=self.device)
        u_hist = torch.as_tensor(u_hist, dtype=torch.float32, device=self.device)

        def rollout_fn(u_samples):
            n = u_samples.shape[0]
            return self.model.rollout(
                x_hist.unsqueeze(0).expand(n, -1, -1),
                u_hist.unsqueeze(0).expand(n, -1, -1),
                u_samples,
            )

        return self._optimize(rollout_fn, x_ref_window, u_ref_window, "transformer_mppi")
