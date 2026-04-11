# Cheat Sheet

このディレクトリで実際に使っているライブラリ、shape、保存/読込、学習、制御、可視化の定番パターンをまとめたメモ。
自分でコードを書くときの参照用。

## Core Shapes

状態と入力の基本 shape はこれ。

```python
x.shape == (4,)      # [x, y, c, s]
u.shape == (2,)      # [v, omega]
```

軌道データはこれ。

```python
x_traj.shape == (T + 1, 4)
u_traj.shape == (T, 2)
```

学習でよく使う batch shape はこれ。

```python
# HistoryWindowDataset
x_hist.shape   == (B, L, 4)
u_hist.shape   == (B, L - 1, 2)
u_roll.shape   == (B, H, 2)
x_target.shape == (B, H, 4)

# LSTMWarmupDataset
x_warm.shape   == (B, W, 4)
u_warm.shape   == (B, W, 2)
x0.shape       == (B, 4)
u_roll.shape   == (B, H, 2)
x_target.shape == (B, H, 4)
```

## Main Libraries

このリポジトリで使っている主要ライブラリはこれ。

- `numpy`
  数値計算、配列操作、CSV/NPZ 保存
- `pandas`
  CSV 読込
- `torch`
  学習、推論、checkpoint 保存
- `matplotlib`
  グラフ保存
- `imageio`
  GIF 保存
- `casadi`
  数式グラフ、外部関数、軌道生成
- `acados_template`
  MPC solver 生成
- `l4casadi`
  PyTorch モデルを CasADi / acados に接続
- `tqdm`
  データ生成進捗表示
- `argparse`
  CLI 引数
- `json`
  比較結果サマリ保存

## Import Templates

数値系。

```python
import numpy as np
import pandas as pd
```

PyTorch 学習系。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
```

可視化系。

```python
import matplotlib.pyplot as plt
import imageio.v2 as imageio
```

制御系。

```python
import casadi as ca
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
import l4casadi
```

## CSV Read / Write

CSV を読む定番。

```python
data = pd.read_csv(csv_file, skipinitialspace=True)
data.columns = data.columns.str.strip()
```

CSV から状態と入力を抜く定番。

```python
x_curr = torch.tensor(data[["x", "y", "c", "s"]].to_numpy(), dtype=torch.float32)
u_curr = torch.tensor(data[["v", "omega"]].to_numpy(), dtype=torch.float32)
x_next = torch.tensor(data[["x_next", "y_next", "c_next", "s_next"]].to_numpy(), dtype=torch.float32)
```

CSV に教師データを書き出す定番。

```python
np.savetxt(
    "./data/nhr_sincos_dataset.csv",
    data_sincos,
    delimiter=",",
    header="x, y, c, s, v, omega, x_next, y_next, c_next, s_next",
    comments="",
)
```

参照軌道 CSV を保存する定番。

```python
ref_points = np.column_stack((x_log, y_log, cos_log, sin_log))
np.savetxt(
    "./track_data/track_data.csv",
    ref_points,
    delimiter=",",
    header="x, y, c, s",
    comments="",
)
```

## NPZ Save / Load

シミュレーション結果を保存する定番。

```python
np.savez(
    "./simulation_logs/result.npz",
    x_log=x_log,
    x_ref_log=x_ref_log,
    u_log=u_log,
    err_log=err_log,
    status_log=np.asarray(status_log),
)
```

読み戻し。

```python
data = np.load("./simulation_logs/result.npz")
x_log = data["x_log"]
```

## Torch Checkpoint Save / Load

保存。

```python
torch.save(
    {
        "model_type": "lstm",
        "model_state": model.state_dict(),
        "config": {
            "x_dim": 4,
            "u_dim": 2,
        },
        "best_val": best_val,
    },
    "./checkpoints/model.pth",
)
```

読込。

```python
checkpoint = torch.load(checkpoint_path, map_location=device)
config = checkpoint["config"]
model.load_state_dict(checkpoint["model_state"])
model.eval()
```

## Array Patterns

縦結合。

```python
all_states = np.vstack(list_of_arrays)
all_states = torch.cat(list_of_tensors, dim=0)
```

列結合。

```python
xy = np.column_stack((x, y))
features = torch.cat((x_hist.reshape(B, -1), u_hist.reshape(B, -1), u_curr), dim=-1)
```

list でログを集めて最後に配列化。

```python
x_log = [x.copy()]
u_log = []

# loop ...
x_log.append(x.copy())
u_log.append(u.copy())

x_log = np.asarray(x_log)
u_log = np.asarray(u_log)
```

## Utility Patterns

割り切れないとエラー。

```python
from utils import exact_div_float

num_steps = exact_div_float(time, control_time_step)
```

ディレクトリを作ってから保存。

```python
import os

os.makedirs("./checkpoints", exist_ok=True)
os.makedirs("./simulation_logs", exist_ok=True)
```

## Dataset Patterns

軌道リストを読み込む。

```python
from nhr_dataset import load_sincos_trajectories

trajectories = load_sincos_trajectories("./data/nhr_sincos_dataset.csv")
```

train / val に軌道単位で分割。

```python
from learning_utils import split_trajectories

train_trajectories, val_trajectories = split_trajectories(
    trajectories,
    train_ratio=0.8,
    seed=0,
)
```

DataLoader を作る。

```python
train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
```

dict batch を device に送る。

```python
from learning_utils import batch_to_device

batch = batch_to_device(batch, device)
```

## Normalization Patterns

train 軌道から平均と標準偏差を作る。

```python
from learning_utils import compute_state_input_normalizers

x_mean, x_std, u_mean, u_std = compute_state_input_normalizers(train_trajectories)
model.set_normalizers(x_mean.to(device), x_std.to(device), u_mean.to(device), u_std.to(device))
```

状態の normalize / denormalize。

```python
x_norm = (x - x_mean) / x_std
x = x_norm * x_std + x_mean
```

## Training Loop Template

最小パターン。

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)

for epoch in range(1, max_epochs + 1):
    model.train()
    for batch in train_loader:
        batch = batch_to_device(batch, device)
        x_pred = model(...)
        loss = F.mse_loss(x_pred, x_target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            ...
```

LSTM で gradient clip を入れる定番。

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
```

`cos, sin` 用の円制約。

```python
c = x_pred[..., 2]
s = x_pred[..., 3]
loss_circle = ((c ** 2 + s ** 2 - 1.0) ** 2).mean()
loss = loss_state + circle_weight * loss_circle
```

## Predictor Patterns

History MLP rollout。

```python
predictor = HistoryPredictor("./checkpoints/history_mlp_model.pth")
x_pred = predictor.predict_rollout(x_hist, u_hist, u_sequence)
```

LSTM rollout。

```python
predictor = LSTMPredictor("./checkpoints/lstm_model.pth")
x_pred, h, c = predictor.predict_rollout(x_warm, u_warm, x0, u_sequence)
```

## CasADi / acados Patterns

連続時間モデル。

```python
model = AcadosModel()
model.x = states
model.u = controls
model.xdot = xdot
model.f_expl_expr = f_expl
model.f_impl_expr = xdot - f_expl
```

離散時間 learned model。

```python
model = AcadosModel()
model.x = x
model.u = u
model.disc_dyn_expr = x_next
model.cost_y_expr = ca.vertcat(x[:4], u)
model.cost_y_expr_e = x[:4]
```

acados OCP の基本設定。

```python
ocp = AcadosOcp()
ocp.model = model
ocp.solver_options.N_horizon = horizon
ocp.cost.cost_type = "NONLINEAR_LS"
ocp.cost.cost_type_e = "NONLINEAR_LS"
ocp.constraints.lbu = u_min
ocp.constraints.ubu = u_max
ocp.constraints.idxbu = np.arange(nu)
ocp.constraints.x0 = np.zeros(nx)
```

離散モデルを使うとき。

```python
ocp.solver_options.integrator_type = "DISCRETE"
```

`l4casadi` を acados に渡す定番。

```python
l4c_model = l4casadi.L4CasADi(
    wrapper,
    batched=True,
    device="cpu",
    name="my_model",
    build_dir="./acados_generated/my_model",
)

ocp.solver_options.model_external_shared_lib_dir = l4c_model.shared_lib_dir
ocp.solver_options.model_external_shared_lib_name = l4c_model.name
```

solver 作成。

```python
solver = AcadosOcpSolver(
    ocp,
    json_file="./acados_generated/my_model.json",
    verbose=False,
)
```

solve。

```python
solver.set(0, "lbx", x0)
solver.set(0, "ubx", x0)
status = solver.solve()
u0 = solver.get(0, "u")
```

## Plot Save Patterns

PNG 保存。

```python
fig, ax = plt.subplots(figsize=(9, 7))
ax.plot(x_ref[:, 0], x_ref[:, 1], "k--", label="reference")
ax.plot(x_log[:, 0], x_log[:, 1], label="plant")
ax.set_aspect("equal")
ax.grid(True)
ax.legend()
plt.tight_layout()
fig.savefig("./simulation_logs/tracking_xy.png", dpi=150, bbox_inches="tight")
```

Agg backend のときだけ `show` を避ける。

```python
if "agg" not in plt.get_backend().lower():
    plt.show()
```

## GIF Save Pattern

```python
from io import BytesIO
import imageio.v2 as imageio

def figure_to_ndarray(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
    buffer.seek(0)
    image = imageio.imread(buffer)
    buffer.close()
    return image

frames = []
for step in range(num_steps):
    fig, ax = plt.subplots()
    ...
    frames.append(figure_to_ndarray(fig))
    plt.close(fig)

imageio.mimsave("./simulation_logs/tracking.gif", frames, fps=12)
```

## TrackBuilder Pattern

軌道生成。

```python
from track_builder import TrackBuilder

builder = TrackBuilder()
(builder
    .add_straight(0.5)
    .add_curve(0.25, 180, turn_left=True)
    .add_straight(1.0)
)
```

`sin/cos` 形式で配列にする。

```python
s_log, x_log, y_log, cos_log, sin_log, k_log = builder.get_numeric_arrays_sincos(ds=0.01)
```

## Frequently Used Run Commands

データ生成。

```bash
python3 make_and_save_data_sincos.py
```

履歴窓 MLP 学習。

```bash
python3 train_history_mlp.py --max_epochs 10 --save_path ./checkpoints/history_mlp_model.pth
```

LSTM 学習。

```bash
python3 train_lstm.py --max_epochs 10 --save_path ./checkpoints/lstm_model.pth
```

open-loop rollout 評価。

```bash
python3 check_history_rollout.py --checkpoint ./checkpoints/history_mlp_model.pth
python3 check_lstm_rollout.py --checkpoint ./checkpoints/lstm_model.pth
```

閉ループ比較。

```bash
python3 compare_control_sim.py --horizon 5
```

短い smoke test。

```bash
python3 compare_control_sim.py --horizon 3 --max_steps 8 --gif_stride 1 --gif_fps 6
```

headless 実行。

```bash
MPLBACKEND=Agg python3 compare_control_sim.py --horizon 5
```

構文チェック。

```bash
python3 -m py_compile *.py
```

## File Map

頻繁に触るファイルだけ抜くとこれ。

- `nhr_function.py`
  物理モデル、入力生成
- `nhr_dataset.py`
  trajectory loader と Dataset
- `history_mlp_model.py`
  有限履歴モデル
- `lstm_model.py`
  LSTM モデル
- `train_history_mlp.py`
  履歴窓モデル学習
- `train_lstm.py`
  LSTM 学習
- `learned_acados_mpc.py`
  learned model を acados へ接続
- `compare_control_sim.py`
  一括比較、PNG/GIF 保存

## Minimal Workflow

新しく何か試すときは、まずこれを順に回す。

```bash
python3 make_and_save_data_sincos.py
python3 train_history_mlp.py
python3 train_lstm.py
python3 compare_control_sim.py --horizon 5
```

## Common Gotchas

- `track_data/track_data.csv` の `dt` と制御側 `control_dt` はそろえる
- `l4casadi` を acados で使うときは `model_external_shared_lib_dir/name` を設定する
- `torch.save` の config は predictor 側で使うので削らない
- `Agg` backend のときは `plt.show()` 前提にしない
- `x_log`, `x_ref_log` は長さを合わせてから RMSE を計算する
- 学習の split は行単位ではなく軌道単位でやる
