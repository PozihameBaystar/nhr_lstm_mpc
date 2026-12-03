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
from nhr_lstm_mpc.data.datasets import HistoryWindowDataset, load_sincos_trajectories
from nhr_lstm_mpc.models.transformer import TransformerDynamicsModel
from nhr_lstm_mpc.utils.learning import batch_to_device, compute_state_input_normalizers, compute_xy_rmse, set_seed, split_trajectories


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv_file", default="./data/nhr_sincos_dataset.csv")
    p.add_argument("--save_path", default="./checkpoints/transformer_model.pth")
    p.add_argument("--history_steps", type=int, default=5)
    p.add_argument("--rollout_steps", type=int, default=20)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--max_epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(); set_seed(a.seed)
    train, val = split_trajectories(load_sincos_trajectories(a.csv_file), seed=a.seed)
    train_loader = DataLoader(HistoryWindowDataset(train, a.history_steps, a.rollout_steps, stride=5), a.batch_size, shuffle=True)
    val_loader = DataLoader(HistoryWindowDataset(val, a.history_steps, a.rollout_steps, stride=10), a.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerDynamicsModel(4, 2, a.history_steps, a.d_model, a.nhead, a.num_layers).to(device)
    xm, xs, um, us = compute_state_input_normalizers(train); model.set_normalizers(xm.to(device), xs.to(device), um.to(device), us.to(device))
    opt = optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5); best = float("inf")
    for epoch in range(1, a.max_epochs + 1):
        metrics = []
        for loader, training in ((train_loader, True), (val_loader, False)):
            model.train(training); total = 0.0; count = 0
            # 検証時は計算グラフを作らない
            with torch.set_grad_enabled(training):
                for batch in loader:
                    batch = batch_to_device(batch, device); pred = model.rollout(batch["x_hist"], batch["u_hist"], batch["u_roll"])
                    loss = F.mse_loss(model.normalize_state(pred), model.normalize_state(batch["x_target"]))
                    if training: opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                    n = batch["x_hist"].shape[0]; total += float(loss.detach()) * n; count += n
            metrics.append(total / max(count, 1))
        print(f"Epoch {epoch:03d}/{a.max_epochs:03d} | train {metrics[0]:.6f} | val {metrics[1]:.6f}")
        if metrics[1] < best:
            best = metrics[1]; os.makedirs(os.path.dirname(a.save_path), exist_ok=True)
            torch.save({"model_type":"transformer", "model_state":model.state_dict(), "config":{"x_dim":4,"u_dim":2,"history_steps":a.history_steps,"d_model":a.d_model,"nhead":a.nhead,"num_layers":a.num_layers,"dim_feedforward":256,"dropout":0.0}, "best_val":best}, a.save_path)


if __name__ == "__main__": main()
