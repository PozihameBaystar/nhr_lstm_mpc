import time

import numpy as np
import torch

from history_predictor import HistoryPredictor
from lstm_predictor import LSTMPredictor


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
        num_samples=512,
        num_iterations=4,
        temperature=10.0,
        noise_sigma=None,
        warm_start_mix=0.8,
        seed=0,
        device="cpu",
    ):
        self.horizon = int(horizon)
        self.num_samples = max(int(num_samples), 2)
        self.num_iterations = max(int(num_iterations), 1)
        self.temperature = max(float(temperature), 1e-6)
        self.warm_start_mix = float(np.clip(warm_start_mix, 0.0, 1.0))
        self.device = torch.device(device)

        self.u_min_np = np.asarray(u_min, dtype=np.float32).reshape(-1)
        self.u_max_np = np.asarray(u_max, dtype=np.float32).reshape(-1)
        self.u_dim = int(self.u_min_np.shape[0])

        if noise_sigma is None:
            noise_sigma = 0.15 * (self.u_max_np - self.u_min_np)
        noise_sigma = np.asarray(noise_sigma, dtype=np.float32)
        if noise_sigma.ndim == 0:
            noise_sigma = np.full(self.u_dim, float(noise_sigma), dtype=np.float32)
        self.noise_sigma_np = np.broadcast_to(noise_sigma, (self.u_dim,)).copy()

        self.Q_t = torch.as_tensor(Q, dtype=torch.float32, device=self.device)
        self.R_t = torch.as_tensor(R, dtype=torch.float32, device=self.device)
        self.Qf_t = torch.as_tensor(Qf, dtype=torch.float32, device=self.device)
        self.u_min_t = torch.as_tensor(self.u_min_np, dtype=torch.float32, device=self.device).view(1, 1, -1)
        self.u_max_t = torch.as_tensor(self.u_max_np, dtype=torch.float32, device=self.device).view(1, 1, -1)
        self.noise_sigma_t = torch.as_tensor(self.noise_sigma_np, dtype=torch.float32, device=self.device).view(1, 1, -1)

        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int(seed))
        self.u_nominal = None

    def reset(self):
        self.u_nominal = None

    def _prepare_nominal(self, u_ref_window):
        u_ref_window = np.asarray(u_ref_window, dtype=np.float32).reshape(self.horizon, self.u_dim)
        if self.u_nominal is None or self.u_nominal.shape != u_ref_window.shape:
            nominal = u_ref_window.copy()
        else:
            shifted = np.vstack((self.u_nominal[1:], self.u_nominal[-1:]))
            nominal = self.warm_start_mix * shifted + (1.0 - self.warm_start_mix) * u_ref_window
        return np.clip(nominal, self.u_min_np, self.u_max_np)

    def _sample_noise(self):
        noise = torch.randn(
            self.num_samples,
            self.horizon,
            self.u_dim,
            generator=self.generator,
            device=self.device,
            dtype=torch.float32,
        )
        noise = noise * self.noise_sigma_t
        noise[0].zero_()
        return noise

    def _compute_tracking_cost(self, x_pred, u_samples, x_ref_window, u_ref_window):
        x_ref_window = torch.as_tensor(x_ref_window, dtype=torch.float32, device=self.device)
        u_ref_window = torch.as_tensor(u_ref_window, dtype=torch.float32, device=self.device)

        u_ref = u_ref_window[: self.horizon]

        input_err = u_samples - u_ref.unsqueeze(0)
        input_cost = _quadratic_stage_cost(input_err, self.R_t)

        if self.horizon > 1:
            stage_ref = x_ref_window[1:self.horizon]
            stage_err = x_pred[:, :-1] - stage_ref.unsqueeze(0)
            state_cost = _quadratic_stage_cost(stage_err, self.Q_t)
        else:
            state_cost = torch.zeros(x_pred.shape[0], dtype=torch.float32, device=self.device)

        terminal_err = x_pred[:, -1] - x_ref_window[self.horizon]
        terminal_cost = _quadratic_terminal_cost(terminal_err, self.Qf_t)
        return state_cost + input_cost + terminal_cost

    def _optimize(self, rollout_fn, x_ref_window, u_ref_window, name):
        nominal = torch.as_tensor(
            self._prepare_nominal(u_ref_window),
            dtype=torch.float32,
            device=self.device,
        )

        tic = time.perf_counter()
        with torch.no_grad():
            for _ in range(self.num_iterations):
                noise = self._sample_noise()
                u_samples = _clip_controls(nominal.unsqueeze(0) + noise, self.u_min_t, self.u_max_t)
                applied_noise = u_samples - nominal.unsqueeze(0)

                x_pred = rollout_fn(u_samples)
                costs = self._compute_tracking_cost(x_pred, u_samples, x_ref_window, u_ref_window)
                finite_mask = torch.isfinite(x_pred).all(dim=2).all(dim=1) & torch.isfinite(costs)
                large_cost = torch.full_like(costs, 1.0e12)
                costs = torch.where(finite_mask, costs, large_cost)
                beta = torch.min(costs)
                weights = torch.softmax(-(costs - beta) / self.temperature, dim=0)
                update = torch.sum(weights[:, None, None] * applied_noise, dim=0)
                nominal = _clip_controls(nominal.unsqueeze(0) + update.unsqueeze(0), self.u_min_t, self.u_max_t)[0]

            x_opt = rollout_fn(nominal.unsqueeze(0))[0]

        solve_time = time.perf_counter() - tic
        u_opt = nominal.detach().cpu().numpy().astype(np.float64)
        x_opt = x_opt.detach().cpu().numpy().astype(np.float64)
        self.u_nominal = u_opt.copy()
        status = "success" if np.isfinite(x_opt).all() and np.isfinite(u_opt).all() else "nonfinite"

        return {
            "status": status,
            "u0": u_opt[0],
            "u_opt": u_opt,
            "x_opt": x_opt,
            "solve_time": solve_time,
            "name": name,
        }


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
        num_samples=512,
        num_iterations=4,
        temperature=10.0,
        noise_sigma=None,
        warm_start_mix=0.8,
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
            warm_start_mix=warm_start_mix,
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
        num_samples=512,
        num_iterations=4,
        temperature=10.0,
        noise_sigma=None,
        warm_start_mix=0.8,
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
            warm_start_mix=warm_start_mix,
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
