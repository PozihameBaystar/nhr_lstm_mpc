try:
    import scripts._bootstrap  # noqa: F401
except ModuleNotFoundError:
    import _bootstrap  # noqa: F401

import argparse
import os

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from nhr_lstm_mpc.utils.learning import batch_to_device, compute_delta_std, compute_state_input_normalizers, compute_xy_rmse, set_seed, split_trajectories
from nhr_lstm_mpc.models.lstm import LSTMDynamicsModel
from nhr_lstm_mpc.data.datasets import LSTMWarmupDataset, load_sincos_trajectories


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_file", type=str, default="./data/nhr_sincos_dataset.csv")
    parser.add_argument("--save_path", type=str, default="./checkpoints/lstm_model.pth")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--warmup_steps", type=int, default=12)
    parser.add_argument("--rollout_steps", type=int, default=30)
    parser.add_argument("--train_stride", type=int, default=2)
    parser.add_argument("--val_stride", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--max_epochs", type=int, default=140)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--head_hidden_dims", type=int, nargs="+", default=[128, 64])
    parser.add_argument("--state_weight", type=float, default=1.0)
    parser.add_argument("--delta_weight", type=float, default=1.0)
    parser.add_argument("--heading_weight", type=float, default=0.2)
    parser.add_argument("--circle_weight", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    return parser


def rollout_loss(
    model,
    x_pred,
    x_target,
    x0,
    state_weight=1.0,
    delta_weight=1.0,
    heading_weight=0.2,
    circle_weight=0.1,
):
    x_pred_norm = model.normalize_state(x_pred)
    x_target_norm = model.normalize_state(x_target)
    loss_state = F.mse_loss(x_pred_norm, x_target_norm)

    x_prev_pred = torch.cat((x0.unsqueeze(1), x_pred[:, :-1]), dim=1)
    x_prev_target = torch.cat((x0.unsqueeze(1), x_target[:, :-1]), dim=1)
    delta_pred = x_pred - x_prev_pred
    delta_target = x_target - x_prev_target
    # delta_std でスケール: 状態変化量のスケールに合わせた正規化
    delta_pred_norm = delta_pred / model.delta_std
    delta_target_norm = delta_target / model.delta_std
    loss_delta = F.mse_loss(delta_pred_norm, delta_target_norm)

    heading_dot = (x_pred[..., 2] * x_target[..., 2] + x_pred[..., 3] * x_target[..., 3]).clamp(-1.0, 1.0)
    loss_heading = (1.0 - heading_dot).mean()

    c = x_pred[..., 2]
    s = x_pred[..., 3]
    loss_circle = ((c ** 2 + s ** 2 - 1.0) ** 2).mean()
    total_loss = (
        state_weight * loss_state
        + delta_weight * loss_delta
        + heading_weight * loss_heading
        + circle_weight * loss_circle
    )
    return total_loss, {
        "state": float(loss_state.detach()),
        "delta": float(loss_delta.detach()),
        "heading": float(loss_heading.detach()),
        "circle": float(loss_circle.detach()),
        "xy_rmse": float(compute_xy_rmse(x_pred, x_target).detach()),
    }


def run_epoch(
    model,
    loader,
    optimizer=None,
    state_weight=1.0,
    delta_weight=1.0,
    heading_weight=0.2,
    circle_weight=0.1,
    grad_clip=1.0,
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    sample_count = 0
    total_state = 0.0
    total_delta = 0.0
    total_heading = 0.0
    total_circle = 0.0
    total_xy_rmse = 0.0

    device = next(model.parameters()).device
    for batch in loader:
        batch = batch_to_device(batch, device)
        x_pred, _, _ = model.rollout_from_warmup(
            batch["x_warm"],
            batch["u_warm"],
            batch["x0"],
            batch["u_roll"],
        )
        loss, logs = rollout_loss(
            model,
            x_pred,
            batch["x_target"],
            batch["x0"],
            state_weight=state_weight,
            delta_weight=delta_weight,
            heading_weight=heading_weight,
            circle_weight=circle_weight,
        )

        if training:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        batch_size = batch["x0"].shape[0]
        sample_count += batch_size
        total_loss += float(loss.detach()) * batch_size
        total_state += logs["state"] * batch_size
        total_delta += logs["delta"] * batch_size
        total_heading += logs["heading"] * batch_size
        total_circle += logs["circle"] * batch_size
        total_xy_rmse += logs["xy_rmse"] * batch_size

    denom = max(sample_count, 1)
    return {
        "loss": total_loss / denom,
        "state": total_state / denom,
        "delta": total_delta / denom,
        "heading": total_heading / denom,
        "circle": total_circle / denom,
        "xy_rmse": total_xy_rmse / denom,
    }


def main():
    args = build_parser().parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    trajectories = load_sincos_trajectories(args.csv_file)
    train_trajectories, val_trajectories = split_trajectories(
        trajectories,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    train_ds = LSTMWarmupDataset(
        train_trajectories,
        warmup_steps=args.warmup_steps,
        rollout_steps=args.rollout_steps,
        stride=args.train_stride,
    )
    val_ds = LSTMWarmupDataset(
        val_trajectories,
        warmup_steps=args.warmup_steps,
        rollout_steps=args.rollout_steps,
        stride=args.val_stride,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = LSTMDynamicsModel(
        x_dim=4,
        u_dim=2,
        hidden_dim=args.hidden_dim,
        head_hidden_dims=args.head_hidden_dims,
    ).to(device)

    x_mean, x_std, u_mean, u_std = compute_state_input_normalizers(train_trajectories)
    delta_std = compute_delta_std(train_trajectories)
    model.set_normalizers(x_mean.to(device), x_std.to(device), u_mean.to(device), u_std.to(device), delta_std=delta_std.to(device))

    print("delta_std:", delta_std.cpu().numpy())

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    best_val = float("inf")

    print("train samples:", len(train_ds))
    print("val samples:", len(val_ds))
    print("x_std:", x_std.cpu().numpy())
    print("u_std:", u_std.cpu().numpy())

    for epoch in range(1, args.max_epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            state_weight=args.state_weight,
            delta_weight=args.delta_weight,
            heading_weight=args.heading_weight,
            circle_weight=args.circle_weight,
            grad_clip=args.grad_clip,
        )
        with torch.no_grad():
            val_metrics = run_epoch(
                model,
                val_loader,
                optimizer=None,
                state_weight=args.state_weight,
                delta_weight=args.delta_weight,
                heading_weight=args.heading_weight,
                circle_weight=args.circle_weight,
                grad_clip=args.grad_clip,
            )

        print(
            f"Epoch {epoch:03d}/{args.max_epochs:03d} | "
            f"train {train_metrics['loss']:.6f} | val {val_metrics['loss']:.6f} | "
            f"val_state {val_metrics['state']:.6f} | val_delta {val_metrics['delta']:.6f} | "
            f"val_heading {val_metrics['heading']:.6f} | val_circle {val_metrics['circle']:.6f} | "
            f"val_xy_rmse {val_metrics['xy_rmse']:.6f}"
        )

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(
                {
                    "model_type": "lstm",
                    "model_state": model.state_dict(),
                    "config": {
                        "x_dim": 4,
                        "u_dim": 2,
                        "hidden_dim": args.hidden_dim,
                        "head_hidden_dims": args.head_hidden_dims,
                        "warmup_steps": args.warmup_steps,
                        "rollout_steps": args.rollout_steps,
                    },
                    "best_val": best_val,
                },
                args.save_path,
            )
            print(f"  saved best model to {args.save_path}")


if __name__ == "__main__":
    main()
