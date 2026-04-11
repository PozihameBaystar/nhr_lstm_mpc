import argparse
import json
import os
from io import BytesIO

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

from control_simulation import (
    run_baseline_acados_sim,
    run_history_acados_sim,
    run_history_mppi_sim,
    run_lstm_acados_sim,
    run_lstm_mppi_sim,
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=[
            "baseline_acados",
            "history_mlp_acados",
            "history_mlp_mppi",
            "lstm_acados",
            "lstm_mppi",
        ],
    )
    parser.add_argument("--ref_path", type=str, default="./track_data/track_data.csv")
    parser.add_argument("--history_checkpoint", type=str, default="./checkpoints/history_mlp_model.pth")
    parser.add_argument("--lstm_checkpoint", type=str, default="./checkpoints/lstm_model.pth")
    parser.add_argument("--control_dt", type=float, default=0.05)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--num_laps", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--mppi_num_samples", type=int, default=256)
    parser.add_argument("--mppi_num_iterations", type=int, default=3)
    parser.add_argument("--mppi_temperature", type=float, default=10.0)
    parser.add_argument("--mppi_noise_sigma_v", type=float, default=None)
    parser.add_argument("--mppi_noise_sigma_omega", type=float, default=None)
    parser.add_argument("--mppi_warm_start_mix", type=float, default=0.8)
    parser.add_argument("--mppi_seed", type=int, default=0)
    parser.add_argument("--mppi_device", type=str, default="cpu")
    parser.add_argument("--summary_path", type=str, default="./simulation_logs/control_comparison_summary.json")
    parser.add_argument("--save_prefix", type=str, default="./simulation_logs")
    parser.add_argument("--summary_fig_path", type=str, default=None)
    parser.add_argument("--xy_fig_path", type=str, default=None)
    parser.add_argument("--gif_path", type=str, default=None)
    parser.add_argument("--gif_fps", type=int, default=12)
    parser.add_argument("--gif_stride", type=int, default=2)
    return parser


def create_summary_figure(results):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for result in results:
        axes[0, 0].plot(result["x_log"][:, 0], result["x_log"][:, 1], label=result["name"])
    axes[0, 0].plot(results[0]["x_ref_log"][:, 0], results[0]["x_ref_log"][:, 1], "--", label="reference")
    axes[0, 0].set_title("XY trajectory")
    axes[0, 0].set_xlabel("x [m]")
    axes[0, 0].set_ylabel("y [m]")
    axes[0, 0].set_aspect("equal")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    for result in results:
        axes[0, 1].plot(np.linalg.norm(result["x_log"][:, :2] - result["x_ref_log"][:, :2], axis=1), label=result["name"])
    axes[0, 1].set_title("Position error norm")
    axes[0, 1].set_xlabel("step")
    axes[0, 1].set_ylabel("error [m]")
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    for result in results:
        axes[1, 0].plot(result["solve_times"], label=result["name"])
    axes[1, 0].set_title("Solve time")
    axes[1, 0].set_xlabel("step")
    axes[1, 0].set_ylabel("time [s]")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    width = 0.25
    indices = np.arange(len(results))
    axes[1, 1].bar(indices - width, [r["rmse_xy"] for r in results], width=width, label="rmse_xy")
    axes[1, 1].bar(indices, [r["success_ratio"] for r in results], width=width, label="success_ratio")
    axes[1, 1].bar(indices + width, [r["mean_solve_time"] for r in results], width=width, label="mean_solve_time")
    axes[1, 1].set_xticks(indices)
    axes[1, 1].set_xticklabels([r["name"] for r in results], rotation=15)
    axes[1, 1].set_title("Summary metrics")
    axes[1, 1].grid(True)
    axes[1, 1].legend()

    plt.tight_layout()
    return fig


def create_xy_figure(results):
    fig, ax = plt.subplots(figsize=(9, 7))

    ref = results[0]["x_ref_log"]
    ax.plot(ref[:, 0], ref[:, 1], "k--", linewidth=2.0, label="reference")

    for result in results:
        ax.plot(
            result["x_log"][:, 0],
            result["x_log"][:, 1],
            linewidth=2.0,
            label=f"{result['name']} (rmse={result['rmse_xy']:.3f} m)",
        )

    ax.set_title("Tracking Result")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    return fig


def _figure_to_ndarray(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
    buffer.seek(0)
    image = imageio.imread(buffer)
    buffer.close()
    return image


def save_tracking_gif(results, gif_path, fps=12, stride=2):
    stride = max(int(stride), 1)
    fps = max(int(fps), 1)

    ref = results[0]["x_ref_log"]
    num_frames = max(len(result["x_log"]) for result in results)
    x_all = [ref[:, 0]] + [result["x_log"][:, 0] for result in results]
    y_all = [ref[:, 1]] + [result["x_log"][:, 1] for result in results]

    x_min = min(np.min(x) for x in x_all)
    x_max = max(np.max(x) for x in x_all)
    y_min = min(np.min(y) for y in y_all)
    y_max = max(np.max(y) for y in y_all)

    x_margin = 0.1 * max(x_max - x_min, 1.0)
    y_margin = 0.1 * max(y_max - y_min, 1.0)

    frames = []
    for step in range(0, num_frames, stride):
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.plot(ref[:, 0], ref[:, 1], "k--", linewidth=2.0, label="reference")

        for result in results:
            curr_step = min(step, len(result["x_log"]) - 1)
            ax.plot(
                result["x_log"][: curr_step + 1, 0],
                result["x_log"][: curr_step + 1, 1],
                linewidth=2.0,
                label=result["name"],
            )
            ax.scatter(
                result["x_log"][curr_step, 0],
                result["x_log"][curr_step, 1],
                s=50,
            )

        ax.set_xlim(x_min - x_margin, x_max + x_margin)
        ax.set_ylim(y_min - y_margin, y_max + y_margin)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(f"Tracking Process (step {step})")
        ax.grid(True)
        ax.legend()
        plt.tight_layout()
        frames.append(_figure_to_ndarray(fig))
        plt.close(fig)

    if (num_frames - 1) % stride != 0:
        final_step = num_frames - 1
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.plot(ref[:, 0], ref[:, 1], "k--", linewidth=2.0, label="reference")
        for result in results:
            ax.plot(result["x_log"][:, 0], result["x_log"][:, 1], linewidth=2.0, label=result["name"])
            ax.scatter(result["x_log"][-1, 0], result["x_log"][-1, 1], s=50)
        ax.set_xlim(x_min - x_margin, x_max + x_margin)
        ax.set_ylim(y_min - y_margin, y_max + y_margin)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(f"Tracking Process (step {final_step})")
        ax.grid(True)
        ax.legend()
        plt.tight_layout()
        frames.append(_figure_to_ndarray(fig))
        plt.close(fig)

    imageio.mimsave(gif_path, frames, fps=fps)


def save_individual_media(results, media_dir, fps=12, stride=2):
    os.makedirs(media_dir, exist_ok=True)

    saved_paths = []
    for result in results:
        xy_path = os.path.join(media_dir, f"{result['name']}_tracking_xy.png")
        gif_path = os.path.join(media_dir, f"{result['name']}_tracking.gif")

        xy_fig = create_xy_figure([result])
        xy_fig.savefig(xy_path, dpi=150, bbox_inches="tight")
        plt.close(xy_fig)

        save_tracking_gif([result], gif_path=gif_path, fps=fps, stride=stride)
        saved_paths.append(
            {
                "name": result["name"],
                "xy_path": xy_path,
                "gif_path": gif_path,
            }
        )

    return saved_paths


def build_results(args):
    valid_controllers = {
        "baseline_acados",
        "history_mlp_acados",
        "history_mlp_mppi",
        "lstm_acados",
        "lstm_mppi",
    }
    invalid = [name for name in args.controllers if name not in valid_controllers]
    if invalid:
        raise ValueError(f"unknown controllers: {invalid}")

    mppi_noise_sigma = None
    if args.mppi_noise_sigma_v is not None or args.mppi_noise_sigma_omega is not None:
        if args.mppi_noise_sigma_v is None or args.mppi_noise_sigma_omega is None:
            raise ValueError("set both --mppi_noise_sigma_v and --mppi_noise_sigma_omega")
        mppi_noise_sigma = np.array(
            [args.mppi_noise_sigma_v, args.mppi_noise_sigma_omega],
            dtype=np.float32,
        )

    controller_map = {
        "baseline_acados": lambda: run_baseline_acados_sim(
            ref_path=args.ref_path,
            control_dt=args.control_dt,
            horizon=args.horizon,
            save_path=os.path.join(args.save_prefix, "baseline_acados_comparison.npz"),
            max_steps=args.max_steps,
            num_laps=args.num_laps,
        ),
        "history_mlp_acados": lambda: run_history_acados_sim(
            checkpoint_path=args.history_checkpoint,
            ref_path=args.ref_path,
            control_dt=args.control_dt,
            horizon=args.horizon,
            save_path=os.path.join(args.save_prefix, "history_mlp_acados_comparison.npz"),
            max_steps=args.max_steps,
            num_laps=args.num_laps,
        ),
        "history_mlp_mppi": lambda: run_history_mppi_sim(
            checkpoint_path=args.history_checkpoint,
            ref_path=args.ref_path,
            control_dt=args.control_dt,
            horizon=args.horizon,
            num_samples=args.mppi_num_samples,
            num_iterations=args.mppi_num_iterations,
            temperature=args.mppi_temperature,
            noise_sigma=mppi_noise_sigma,
            warm_start_mix=args.mppi_warm_start_mix,
            seed=args.mppi_seed,
            device=args.mppi_device,
            save_path=os.path.join(args.save_prefix, "history_mlp_mppi_comparison.npz"),
            max_steps=args.max_steps,
            num_laps=args.num_laps,
        ),
        "lstm_acados": lambda: run_lstm_acados_sim(
            checkpoint_path=args.lstm_checkpoint,
            ref_path=args.ref_path,
            control_dt=args.control_dt,
            horizon=args.horizon,
            save_path=os.path.join(args.save_prefix, "lstm_acados_comparison.npz"),
            max_steps=args.max_steps,
            num_laps=args.num_laps,
        ),
        "lstm_mppi": lambda: run_lstm_mppi_sim(
            checkpoint_path=args.lstm_checkpoint,
            ref_path=args.ref_path,
            control_dt=args.control_dt,
            horizon=args.horizon,
            num_samples=args.mppi_num_samples,
            num_iterations=args.mppi_num_iterations,
            temperature=args.mppi_temperature,
            noise_sigma=mppi_noise_sigma,
            warm_start_mix=args.mppi_warm_start_mix,
            seed=args.mppi_seed,
            device=args.mppi_device,
            save_path=os.path.join(args.save_prefix, "lstm_mppi_comparison.npz"),
            max_steps=args.max_steps,
            num_laps=args.num_laps,
        ),
    }
    return [controller_map[name]() for name in args.controllers]


def main():
    args = build_parser().parse_args()
    os.makedirs(args.save_prefix, exist_ok=True)

    summary_fig_path = (
        args.summary_fig_path
        if args.summary_fig_path is not None
        else os.path.join(args.save_prefix, "control_comparison_summary.png")
    )
    xy_fig_path = (
        args.xy_fig_path
        if args.xy_fig_path is not None
        else os.path.join(args.save_prefix, "control_tracking_xy.png")
    )
    gif_path = (
        args.gif_path
        if args.gif_path is not None
        else os.path.join(args.save_prefix, "control_tracking.gif")
    )
    individual_media_dir = os.path.join(args.save_prefix, "individual_media")

    results = build_results(args)

    summary = {
        result["name"]: {
            "rmse_xy": result["rmse_xy"],
            "success_ratio": result["success_ratio"],
            "mean_solve_time": result["mean_solve_time"],
        }
        for result in results
    }
    with open(args.summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    summary_fig = create_summary_figure(results)
    summary_fig.savefig(summary_fig_path, dpi=150, bbox_inches="tight")

    xy_fig = create_xy_figure(results)
    xy_fig.savefig(xy_fig_path, dpi=150, bbox_inches="tight")

    save_tracking_gif(
        results,
        gif_path=gif_path,
        fps=args.gif_fps,
        stride=args.gif_stride,
    )
    individual_media = save_individual_media(
        results,
        media_dir=individual_media_dir,
        fps=args.gif_fps,
        stride=args.gif_stride,
    )

    print(json.dumps(summary, indent=2))
    print(f"saved summary figure: {summary_fig_path}")
    print(f"saved xy figure: {xy_fig_path}")
    print(f"saved tracking gif: {gif_path}")
    for item in individual_media:
        print(f"saved individual xy figure ({item['name']}): {item['xy_path']}")
        print(f"saved individual tracking gif ({item['name']}): {item['gif_path']}")

    if "agg" not in plt.get_backend().lower():
        plt.show()

    plt.close(summary_fig)
    plt.close(xy_fig)


if __name__ == "__main__":
    main()
