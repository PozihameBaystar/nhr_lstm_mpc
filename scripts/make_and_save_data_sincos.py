try:
    import scripts._bootstrap  # noqa: F401
except ModuleNotFoundError:
    import _bootstrap  # noqa: F401

import argparse
import os

import numpy as np
from tqdm import tqdm

from nhr_lstm_mpc.dynamics.unicycle import make_twist_balanced, ss_disc_sincos_nhr


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_path", type=str, default="./data/nhr_sincos_dataset.csv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--num_episodes", type=int, default=500)
    parser.add_argument("--steps_per_episode", type=int, default=400)
    parser.add_argument("--init_xy_range", type=float, default=1.5)
    parser.add_argument("--v_limit", type=float, default=2.0)
    parser.add_argument("--omega_limit", type=float, default=1.0)
    parser.add_argument("--accel_limit_v", type=float, default=0.9)
    parser.add_argument("--accel_limit_omega", type=float, default=0.9)
    parser.add_argument("--switch_prob", type=float, default=0.20)
    parser.add_argument("--edge_prob", type=float, default=0.55)
    parser.add_argument("--edge_level_min", type=float, default=0.7)
    parser.add_argument("--filter_tau", type=float, default=0.35)
    parser.add_argument("--noise_std_v", type=float, default=0.02)
    parser.add_argument("--noise_std_omega", type=float, default=0.015)
    return parser


def _sample_initial_state(rng, init_xy_range):
    x = rng.uniform(-init_xy_range, init_xy_range)
    y = rng.uniform(-init_xy_range, init_xy_range)
    theta = rng.uniform(-np.pi, np.pi)
    return np.array([x, y, np.cos(theta), np.sin(theta)], dtype=np.float64)


def _print_stats(data):
    u = data[:, 4:6]
    x = data[:, :4]
    speed = np.linalg.norm(x[:, :2], axis=1)

    print("dataset stats:")
    print("  samples:", len(data))
    print("  control mean [v, omega]:", u.mean(axis=0))
    print("  control std  [v, omega]:", u.std(axis=0))
    print("  control min  [v, omega]:", u.min(axis=0))
    print("  control max  [v, omega]:", u.max(axis=0))
    print("  position radius mean/std:", float(speed.mean()), float(speed.std()))
    if len(u) > 1:
        corr_v = np.corrcoef(u[:-1, 0], u[1:, 0])[0, 1]
        corr_w = np.corrcoef(u[:-1, 1], u[1:, 1])[0, 1]
        print("  lag-1 corr [v, omega]:", np.array([corr_v, corr_w]))


def main():
    args = build_parser().parse_args()
    rng = np.random.default_rng(args.seed)

    control_limit = np.array([args.v_limit, args.omega_limit], dtype=np.float64)
    accel_limit = np.array([args.accel_limit_v, args.accel_limit_omega], dtype=np.float64)
    noise_std = np.array([args.noise_std_v, args.noise_std_omega], dtype=np.float64)

    rows = []

    for _ in tqdm(range(args.num_episodes), desc="episodes"):
        x = _sample_initial_state(rng, args.init_xy_range)
        u_traj = make_twist_balanced(
            num_steps=args.steps_per_episode,
            control_time_step=args.dt,
            control_limit=control_limit,
            accel_limit=accel_limit,
            switch_prob=args.switch_prob,
            edge_prob=args.edge_prob,
            edge_level_min=args.edge_level_min,
            filter_tau=args.filter_tau,
            noise_std=noise_std,
            rng=rng,
        )

        for u in u_traj:
            x_next = ss_disc_sincos_nhr(x, u, args.dt)
            rows.append(np.hstack((x, u, x_next)))
            x = x_next

    data = np.asarray(rows, dtype=np.float64)

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    np.savetxt(
        args.save_path,
        data,
        delimiter=",",
        header="x, y, c, s, v, omega, x_next, y_next, c_next, s_next",
        comments="",
    )
    _print_stats(data)
    print("saved:", args.save_path)


if __name__ == "__main__":
    main()
