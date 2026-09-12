try:
    import scripts._bootstrap  # noqa: F401
except ModuleNotFoundError:
    import _bootstrap  # noqa: F401

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from nhr_lstm_mpc.predictors.history import HistoryPredictor
from nhr_lstm_mpc.data.datasets import load_sincos_trajectories
from nhr_lstm_mpc.dynamics.unicycle import ss_disc_sincos_nhr


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_file", type=str, default="./data/nhr_sincos_dataset.csv")
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/history_mlp_model.pth")
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--save_path", type=str, default="./simulation_logs/history_rollout_check.npz")
    return parser


def rollout_true_model(x0, u_sequence, dt):
    states = [np.asarray(x0, dtype=np.float64).copy()]
    x = states[0].copy()

    for u in u_sequence:
        x = ss_disc_sincos_nhr(x, u, dt)
        states.append(x.copy())

    return np.asarray(states)


def main():
    args = build_parser().parse_args()
    predictor = HistoryPredictor(args.checkpoint)
    trajectories = load_sincos_trajectories(args.csv_file)

    history_steps = predictor.config["history_steps"]
    true_rmse_list = []
    pred_rmse_list = []
    xy_rmse_list = []
    saved = None

    for x_traj, u_traj in trajectories:
        x_np = x_traj.numpy().astype(np.float64)
        u_np = u_traj.numpy().astype(np.float64)

        if len(u_np) < history_steps:
            continue

        x_hist = x_np[:history_steps]
        u_hist = u_np[:history_steps - 1]
        u_roll = u_np[history_steps - 1:]

        pred_roll = predictor.predict_rollout(x_hist, u_hist, u_roll)
        pred_states = np.vstack((x_hist, pred_roll))
        true_roll = rollout_true_model(x_np[history_steps - 1], u_roll, args.dt)
        true_states = np.vstack((x_hist[:-1], true_roll))

        aligned_target = x_np
        pred_rmse = np.sqrt(np.mean((pred_states - aligned_target) ** 2, axis=0))
        true_rmse = np.sqrt(np.mean((true_states - aligned_target) ** 2, axis=0))
        xy_rmse = np.sqrt(np.mean(np.sum((pred_states[:, :2] - aligned_target[:, :2]) ** 2, axis=1)))

        pred_rmse_list.append(pred_rmse)
        true_rmse_list.append(true_rmse)
        xy_rmse_list.append(xy_rmse)

        if saved is None:
            saved = {
                "pred_states": pred_states,
                "true_states": true_states,
                "target_states": aligned_target,
                "inputs": u_np,
            }

    pred_rmse_array = np.asarray(pred_rmse_list)
    true_rmse_array = np.asarray(true_rmse_list)

    print("True model RMSE mean:", true_rmse_array.mean(axis=0))
    print("History model rollout RMSE mean:", pred_rmse_array.mean(axis=0))
    print("History model rollout XY RMSE mean:", float(np.mean(xy_rmse_list)))

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    np.savez(
        args.save_path,
        true_rmse=true_rmse_array,
        pred_rmse=pred_rmse_array,
        pred_states=saved["pred_states"],
        true_states=saved["true_states"],
        target_states=saved["target_states"],
        inputs=saved["inputs"],
    )

    time_axis = np.arange(saved["target_states"].shape[0]) * args.dt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(saved["target_states"][:, 0], saved["target_states"][:, 1], label="recorded")
    axes[0, 0].plot(saved["true_states"][:, 0], saved["true_states"][:, 1], "--", label="true model")
    axes[0, 0].plot(saved["pred_states"][:, 0], saved["pred_states"][:, 1], label="history mlp")
    axes[0, 0].set_title("Trajectory rollout")
    axes[0, 0].set_xlabel("x [m]")
    axes[0, 0].set_ylabel("y [m]")
    axes[0, 0].set_aspect("equal")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    axes[0, 1].plot(time_axis, np.linalg.norm(saved["true_states"][:, :2] - saved["target_states"][:, :2], axis=1), label="true")
    axes[0, 1].plot(time_axis, np.linalg.norm(saved["pred_states"][:, :2] - saved["target_states"][:, :2], axis=1), label="history mlp")
    axes[0, 1].set_title("Position error norm")
    axes[0, 1].set_xlabel("time [s]")
    axes[0, 1].set_ylabel("error [m]")
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    axes[1, 0].plot(time_axis[:-1], saved["inputs"][:, 0], label="v")
    axes[1, 0].plot(time_axis[:-1], saved["inputs"][:, 1], label="omega")
    axes[1, 0].set_title("Input sequence")
    axes[1, 0].set_xlabel("time [s]")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    axes[1, 1].plot(time_axis, saved["target_states"][:, 2], label="c recorded")
    axes[1, 1].plot(time_axis, saved["target_states"][:, 3], label="s recorded")
    axes[1, 1].plot(time_axis, saved["pred_states"][:, 2], "--", label="c pred")
    axes[1, 1].plot(time_axis, saved["pred_states"][:, 3], "--", label="s pred")
    axes[1, 1].set_title("Orientation states")
    axes[1, 1].set_xlabel("time [s]")
    axes[1, 1].grid(True)
    axes[1, 1].legend()

    plt.tight_layout()
    if "agg" not in plt.get_backend().lower():
        plt.show()


if __name__ == "__main__":
    main()
