# Coding Vocabulary for `nhr_lstm_mpc`

このファイルは、このディレクトリのコードを自分で書けるようになるための
「単語帳 + 熟語帳 + 写経教材」です。

`CHEATSHEET.md` は参照用の早見表で、こちらは
「何をいつ使うか」「どう覚えるか」まで含めた学習用です。

## 1. まず全体像を頭に入れる

この repo の作業は、だいたい次の流れです。

1. ダイナミクスでデータを生成する
2. `CSV` を読んで軌道データに分ける
3. `PyTorch` で learned dynamics を学習する
4. predictor wrapper で推論しやすくする
5. learned model を rollout で検証する
6. `acados` に載せて閉ループ制御を比較する
7. `npz / json / png / gif` に結果を保存する

これを日本語にすると、

- データを作る
- データを読む
- モデルを学習する
- モデルを使いやすく包む
- 予測精度を確認する
- 制御器として使う
- 結果を残す

という流れです。

## 2. この repo で最優先で覚える単語帳

### `state`

ロボットの状態です。この repo では主に

```python
x = [x, y, c, s]
```

です。ここで

- `x`: 位置 x
- `y`: 位置 y
- `c`: `cos(theta)`
- `s`: `sin(theta)`

です。

`theta` をそのまま持たずに `cos, sin` を持つのは、角度の不連続を避けたいからです。

### `input` / `control`

制御入力です。

```python
u = [v, omega]
```

- `v`: 並進速度
- `omega`: 角速度

### `trajectory`

時系列の並びです。

```python
x_traj.shape == (T + 1, 4)
u_traj.shape == (T, 2)
```

1 ステップ進むごとに入力は 1 個、状態は始点を含むので 1 個多いです。

### `rollout`

モデルを 1 step だけでなく、何ステップも連続で回していくことです。

```python
x_{k+1} = f(x_k, u_k)
```

を何回もつなげます。

### `warmup`

LSTM の内部状態 `h, c` を、過去の実測系列から初期化する区間です。

### `history window`

LSTM を使わず、過去の有限個の状態と入力をまとめて 1 つの特徴量として使う窓です。

### `checkpoint`

学習済み重みと設定値を保存したファイルです。

```python
./checkpoints/lstm_model.pth
./checkpoints/history_mlp_model.pth
```

### `predictor`

checkpoint を読み込んで、
`numpy` っぽく予測できるようにしたラッパです。

- `HistoryPredictor`
- `LSTMPredictor`

### `reference`

追従したい目標軌道です。

```python
./track_data/track_data.csv
```

### `augmented state`

MPC に渡すために、現在状態だけでなく履歴や hidden state まで含めて拡張した状態です。

## 3. ライブラリ単語帳

この repo での役割だけに絞るとこうなります。

| ライブラリ | 何に使うか | 覚えるべき定番 |
| --- | --- | --- |
| `numpy` | 数値計算、ログ保存、配列整形 | `np.array`, `np.asarray`, `np.vstack`, `np.column_stack`, `np.savez`, `np.savetxt` |
| `pandas` | CSV を読む | `pd.read_csv(...)` |
| `torch` | 学習と推論 | `torch.tensor`, `DataLoader`, `model.to(device)`, `torch.save`, `torch.load` |
| `matplotlib` | グラフ保存 | `plt.subplots`, `ax.plot`, `fig.savefig` |
| `imageio` | GIF 保存 | `imageio.mimsave` |
| `argparse` | CLI 引数 | `parser.add_argument(...)` |
| `json` | 軽いサマリ保存 | `json.dump` |
| `os` | ディレクトリ作成 | `os.makedirs(..., exist_ok=True)` |
| `casadi` | 数式モデル定義 | `SX.sym`, `vertcat` |
| `acados_template` | MPC solver 構築 | `AcadosModel`, `AcadosOcp`, `AcadosOcpSolver` |
| `l4casadi` | PyTorch を CasADi/acados に接続 | `l4casadi.L4CasADi(...)` |
| `tqdm` | 進捗表示 | `for _ in tqdm(range(...))` |

## 4. まず暗記したい「保存」の熟語帳

ここは混乱しやすいので、用途で丸暗記した方が早いです。

### CSV に保存したい

人間が見やすい表形式にしたいときです。

```python
np.savetxt(
    "./data/nhr_sincos_dataset.csv",
    data_sincos,
    delimiter=",",
    header="x, y, c, s, v, omega, x_next, y_next, c_next, s_next",
    comments="",
)
```

覚え方:

- テキストの表にしたい -> `np.savetxt`
- 区切り文字は `delimiter=","`
- ヘッダを書くと後で読みやすい

### CSV を読みたい

```python
data = pd.read_csv(csv_file, skipinitialspace=True)
data.columns = data.columns.str.strip()
```

覚え方:

- CSV を読む -> まず `pandas`
- 列名の空白事故を避ける -> `str.strip()`

### 1 個の配列をバイナリ保存したい

```python
np.save("./tmp/x_log.npy", x_log)
```

これはこの repo では主役ではないですが、単独配列だけならこれです。

### 複数の配列をまとめて保存したい

この repo ではこれがかなり重要です。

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

覚え方:

- 配列が複数ある -> `np.savez`
- 実験結果をまとめる -> `np.savez`
- `status_log` みたいな list は先に `np.asarray(...)`

### `npz` を読みたい

```python
data = np.load("./simulation_logs/result.npz")
x_log = data["x_log"]
u_log = data["u_log"]
```

### 数字だけのサマリを保存したい

```python
summary = {
    "rmse_xy": 0.123,
    "success_ratio": 0.98,
}

with open("./simulation_logs/summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
```

覚え方:

- 軽い辞書データ -> `json.dump`
- 実験比較の要約 -> `json`

### モデルを保存したい

```python
torch.save(
    {
        "model_type": "lstm",
        "model_state": model.state_dict(),
        "config": {
            "x_dim": 4,
            "u_dim": 2,
            "hidden_dim": 64,
        },
        "best_val": best_val,
    },
    "./checkpoints/model.pth",
)
```

覚え方:

- 学習済み重み -> `torch.save`
- 重みだけでなく設定も一緒に保存

### モデルを読みたい

```python
checkpoint = torch.load(checkpoint_path, map_location=device)
config = checkpoint["config"]
model.load_state_dict(checkpoint["model_state"])
model.eval()
```

## 5. 配列操作の熟語帳

### list に貯めて最後に配列化する

シミュレーションではこれが定番です。

```python
x_log = [x.copy()]
u_log = []

for k in range(sim_steps):
    ...
    x_log.append(x.copy())
    u_log.append(u.copy())

x_log = np.asarray(x_log)
u_log = np.asarray(u_log)
```

覚え方:

- ループ内で毎回 `np.vstack` はしない
- まず `list.append`
- 最後に `np.asarray`

### 縦に並べる

```python
all_states = np.vstack(list_of_arrays)
all_states_torch = torch.cat(list_of_tensors, dim=0)
```

### 横に並べる

```python
ref_points = np.column_stack((x_log, y_log, cos_log, sin_log))
```

### 特徴量を 1 本のベクトルに潰す

```python
features = torch.cat(
    (x_hist.reshape(B, -1), u_hist.reshape(B, -1), u_curr),
    dim=-1,
)
```

## 6. PyTorch 熟語帳

### device を決める

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

### dataset から DataLoader を作る

```python
train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
```

### dict batch をまとめて device に送る

```python
from learning_utils import batch_to_device

batch = batch_to_device(batch, device)
```

### train / eval を切り替える

```python
model.train()
...
model.eval()
with torch.no_grad():
    ...
```

### optimizer はまず `Adam`

```python
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
```

### MSE を基本損失にする

```python
loss = F.mse_loss(x_pred, x_target)
```

この repo では正規化後の状態で MSE を取ることが多いです。

### `cos, sin` の円制約を入れる

`c^2 + s^2 = 1` を保ちたいので、補助損失を入れています。

```python
c = x_pred[..., 2]
s = x_pred[..., 3]
loss_circle = ((c ** 2 + s ** 2 - 1.0) ** 2).mean()
loss = loss_state + circle_weight * loss_circle
```

### 逆伝播の最小テンプレ

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

### LSTM では gradient clip を入れる

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
```

## 7. データセットと shape の熟語帳

この repo を書くときに shape 感覚が一番重要です。

### 軌道の基本 shape

```python
x_traj.shape == (T + 1, 4)
u_traj.shape == (T, 2)
```

### `HistoryWindowDataset`

```python
x_hist.shape   == (B, L, 4)
u_hist.shape   == (B, L - 1, 2)
u_roll.shape   == (B, H, 2)
x_target.shape == (B, H, 4)
```

意味:

- `x_hist`: 過去状態列
- `u_hist`: その間の過去入力列
- `u_roll`: これから入れる入力列
- `x_target`: 予測したい将来状態列

### `LSTMWarmupDataset`

```python
x_warm.shape   == (B, W, 4)
u_warm.shape   == (B, W, 2)
x0.shape       == (B, 4)
u_roll.shape   == (B, H, 2)
x_target.shape == (B, H, 4)
```

意味:

- `x_warm`, `u_warm`: hidden state 初期化用
- `x0`: rollout 開始状態
- `u_roll`: 将来入力列
- `x_target`: 将来状態列

## 8. 学習スクリプトの骨格

学習スクリプトは、ほぼこの順で書いています。

```python
def main():
    args = build_parser().parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trajectories = load_sincos_trajectories(args.csv_file)
    train_trajectories, val_trajectories = split_trajectories(
        trajectories,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    train_ds = ...
    val_ds = ...
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = MyModel(...).to(device)

    x_mean, x_std, u_mean, u_std = compute_state_input_normalizers(train_trajectories)
    model.set_normalizers(x_mean.to(device), x_std.to(device), u_mean.to(device), u_std.to(device))

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_val = float("inf")

    for epoch in range(1, args.max_epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer=optimizer)
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, optimizer=None)

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(..., args.save_path)
```

この順番を覚えると、だいたい自力で学習コードが書けます。

## 9. `argparse` の熟語帳

新しいスクリプトを書くときは、まずこれを書いておくと楽です。

```python
import argparse

def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_file", type=str, default="./data/nhr_sincos_dataset.csv")
    parser.add_argument("--save_path", type=str, default="./simulation_logs/result.npz")
    parser.add_argument("--dt", type=float, default=0.05)
    return parser
```

覚え方:

- パスは `str`
- ステップ幅や学習率は `float`
- horizon や epoch は `int`

## 10. predictor の熟語帳

checkpoint を読んで、外側から簡単に使えるようにするパターンです。

```python
class MyPredictor:
    def __init__(self, checkpoint_path, device="cpu"):
        self.device = torch.device(device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        config = checkpoint["config"]

        self.model = MyModel(...).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.config = config

    @torch.no_grad()
    def predict_rollout(self, ...):
        ...
        return y.cpu().numpy()
```

覚え方:

- 外で `numpy`
- 中で `torch`
- 出るときまた `numpy`

## 11. 制御シミュレーションの熟語帳

閉ループシミュレーションの基本テンプレはこうです。

```python
ref_manager = ReferenceManager(ref_path, dt=control_dt)
controller = MyController(...)

x = ref_manager.get_state(0)
x_log = [x.copy()]
x_ref_log = [ref_manager.get_state(0)]
u_log = []
err_log = []
status_log = []

for k in range(sim_steps):
    x_ref_window, u_ref_window = ref_manager.get_window(k, horizon)
    sol = controller.solve(x, x_ref_window, u_ref_window)

    u = np.clip(sol["u0"], u_min, u_max)
    x = plant_dynamics(x, u, control_dt)

    x_log.append(x.copy())
    x_ref_log.append(ref_manager.get_state(k + 1))
    u_log.append(u.copy())
    err_log.append(x[:2] - x_ref_window[0, :2])
    status_log.append(sol["status"])
```

覚え方:

- 参照を窓で切る
- solver を解く
- 入力を `clip`
- 真のダイナミクスで 1 ステップ進める
- ログを積む

## 12. 可視化の熟語帳

### まずは `plot -> label -> grid -> legend -> savefig`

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

### GIF を作る

```python
frames = []
for step in range(num_steps):
    fig, ax = plt.subplots()
    ...
    frames.append(_figure_to_ndarray(fig))
    plt.close(fig)

imageio.mimsave("./simulation_logs/tracking.gif", frames, fps=12)
```

## 13. 制御・学習でよく使う英単語の熟語帳

コードを読むための意味づけです。

| 単語 | コードでの意味 |
| --- | --- |
| `rollout` | モデルを連続時間方向に何ステップも回す |
| `warmup` | LSTM の hidden state 初期化用の過去系列 |
| `history` | 有限個の過去状態・入力 |
| `window` | ある長さで切り出した区間 |
| `reference` | 目標軌道 |
| `augmented` | 追加情報を含めて拡張した |
| `normalizer` | 平均・標準偏差で正規化するための量 |
| `checkpoint` | 学習済み重み + 設定 |
| `wrapper` | 既存クラスを別用途向けに包むもの |
| `baseline` | 比較用の標準手法 |
| `closed-loop` | 状態を見て入力を決める制御ループ |
| `open-loop` | 途中で観測を使わず入力列を流す |
| `RMSE` | 二乗平均平方根誤差 |
| `success_ratio` | solver が成功した割合 |

## 14. 最低限覚えるべきコマンド集

### データ生成

```bash
python3 make_and_save_data_sincos.py
```

### 参照軌道生成

```bash
python3 build_track_data.py
```

### History MLP 学習

```bash
python3 train_history_mlp.py \
  --max_epochs 50 \
  --history_steps 5 \
  --rollout_steps 20 \
  --save_path ./checkpoints/history_mlp_model.pth
```

### LSTM 学習

```bash
python3 train_lstm.py \
  --max_epochs 50 \
  --warmup_steps 10 \
  --rollout_steps 20 \
  --save_path ./checkpoints/lstm_model.pth
```

### rollout 評価

```bash
python3 check_history_rollout.py --checkpoint ./checkpoints/history_mlp_model.pth
python3 check_lstm_rollout.py --checkpoint ./checkpoints/lstm_model.pth
```

### 閉ループ比較

```bash
python3 compare_control_sim.py --horizon 20
```

### 厳密モデル MPC だけ試す

```bash
python3 run_acados_sim.py
```

## 15. 自力で書けるようになるための写経メニュー

丸暗記ではなく、手で 1 回書くとかなり定着します。

### Level 1: 保存だけ写経する

目標:

- `np.savetxt`
- `np.savez`
- `json.dump`
- `torch.save`

を使い分けられるようにする。

課題:

1. ランダムな `x_log, u_log` を作る
2. `csv` と `npz` の両方に保存する
3. `json` に平均値だけ保存する

### Level 2: CSV を読んで軌道に分ける

手本:

- `load_sincos_trajectories`

目標:

- `pd.read_csv`
- 列抽出
- `torch.tensor(...)`
- trajectory の切り出し

を自分で書けるようにする。

### Level 3: 最小の train script を書く

手本:

- `train_history_mlp.py`
- `train_lstm.py`

目標:

- `argparse`
- `DataLoader`
- `optimizer`
- train / val loop
- best checkpoint 保存

を自力で並べられるようにする。

### Level 4: predictor wrapper を書く

手本:

- `history_predictor.py`
- `lstm_predictor.py`

目標:

- `torch.load`
- `model.load_state_dict`
- `@torch.no_grad()`
- `numpy <-> torch` 変換

を自然に書けるようにする。

### Level 5: 閉ループシミュレーションを書く

手本:

- `run_acados_sim.py`
- `control_simulation.py`

目標:

- `ref_manager.get_window`
- `controller.solve`
- `np.clip`
- `x_log / u_log / err_log`
- `np.savez`

を 1 本の流れとして書けるようにする。

## 16. 迷ったときの最短ルール

迷ったら次のルールでかなり解決できます。

- 表形式の保存なら `np.savetxt`
- 実験結果をまとめるなら `np.savez`
- モデル保存は `torch.save`
- CSV 読込は `pd.read_csv`
- 学習は `DataLoader -> model.to(device) -> Adam -> loss.backward()`
- 評価は `model.eval()` と `torch.no_grad()`
- ログは `list.append` して最後に `np.asarray`
- 比較結果の数値要約は `json.dump`

## 17. このファイルの使い方

おすすめの使い方はこうです。

1. まず `Section 4` の保存系を暗記する
2. 次に `Section 6` と `Section 8` の学習パターンを写経する
3. その後 `Section 11` の閉ループテンプレを写経する
4. 実作業では `CHEATSHEET.md` を早見表として横に置く

「今何をしたいか」を日本語で言えれば、だいたい対応する熟語があります。

- CSV に保存したい
- 学習済みモデルを読みたい
- rollout したい
- 閉ループ結果を残したい
- 図を保存したい

この日本語と熟語が結びつくと、自分で書く速度がかなり上がります。
