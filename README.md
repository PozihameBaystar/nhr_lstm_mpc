# nhr_lstm_mpc

非ホロノミックなユニサイクル型ロボットを題材に、

- 真の離散ダイナミクスによるデータ生成
- learned dynamics の学習
- learned dynamics を使う MPC / MPPI
- 厳密モデルベースラインとの閉ループ比較

をまとめたリポジトリです。

主状態は

```text
x = [x, y, cos(theta), sin(theta)]
u = [v, omega]
```

です。角度を `theta` ではなく `cos(theta), sin(theta)` で持つことで、
角度ラップの不連続を避けています。

理論や用語まで含めた詳しい解説は次を参照してください。

- [CHEATSHEET.md](./CHEATSHEET.md)
- [CODING_VOCAB.md](./CODING_VOCAB.md)

## リポジトリの目的

この repo は、単に 1 個の controller を動かすだけではなく、
「学習モデルを制御に載せる一連の流れ」をコードとして切り分けて持つことを目的にしています。

具体的には次を比較できます。

- 厳密モデル + acados MPC
- 厳密モデル + MPPI
- History MLP learned dynamics + acados MPC
- History MLP learned dynamics + MPPI
- LSTM learned dynamics + acados MPC
- LSTM learned dynamics + MPPI

## 実装の全体像

全体の流れは次です。

```text
真のダイナミクス
  -> 学習データ生成
  -> 系列データセット化
  -> learned dynamics 学習
  -> predictor / wrapper 化
  -> MPC / MPPI に接続
  -> 閉ループ比較
  -> npz / json / png / gif 保存
```

## 主要な状態・データ形式

### 状態と入力

```python
x.shape == (4,)   # [x, y, c, s]
u.shape == (2,)   # [v, omega]
```

### 1-step 学習データ

```python
[x, y, c, s, v, omega, x_next, y_next, c_next, s_next]
```

### 軌道データ

```python
x_traj.shape == (T + 1, 4)
u_traj.shape == (T, 2)
```

### 閉ループログ

各シミュレーション関数は概ね次のキーを持つ `dict` を返します。

```python
{
    "name": ...,
    "x_log": ...,
    "x_ref_log": ...,
    "ref_index_log": ...,
    "u_log": ...,
    "err_log": ...,
    "status_log": ...,
    "solve_times": ...,
    "rmse_xy": ...,
    "success_ratio": ...,
    "mean_solve_time": ...,
}
```

この形式のまま `npz` に保存し、あとから図や GIF を再生成できる構成になっています。

## ディレクトリ構成

```text
nhr_lstm_mpc/
├── nhr_lstm_mpc/           # 再利用可能なパッケージ本体
│   ├── dynamics/ data/ models/ predictors/
│   ├── control/ reference/ simulation/ utils/
├── scripts/                # 学習・評価・実験の実行入口
├── notebooks/              # 調査・可視化用 notebook
├── data/                   # 学習用 CSV
├── track_data/             # 参照軌道 CSV
├── checkpoints/            # 学習済みモデル
├── simulation_logs/        # 閉ループ結果・summary
├── acados_generated/       # acados 生成物
├── pyproject.toml
├── CHEATSHEET.md
├── CODING_VOCAB.md
└── README.md
```

パッケージはルート直下にあるため、リポジトリのルートからモジュールとして実行できます。

```bash
python3 -m scripts.train_lstm
```

## ファイルごとの役割

### 1. 真のダイナミクスと参照軌道

- [unicycle.py](./nhr_lstm_mpc/dynamics/unicycle.py)
  非ホロノミックロボットの離散時間状態遷移関数です。
  `Euler`, `RK4`, `ZOH`, `sincos` 版が入っています。
  データ生成用の入力列生成関数もここにあります。

- [track_builder.py](./nhr_lstm_mpc/reference/track_builder.py)
  直線、円弧、クロソイドをつないでトラックを作るビルダです。
  数値配列生成と CasADi 関数生成の両方を持ちます。

- [build_track_data.py](./scripts/build_track_data.py)
  `TrackBuilder` を使って参照軌道を `track_data/track_data.csv` に保存するスクリプトです。

- [reference_manager.py](./nhr_lstm_mpc/reference/reference_manager.py)
  参照軌道 CSV を読み込み、
  `x_ref_window`, `u_ref_window` を切り出すクラスです。
  `time_scroll` と `nearest_waypoint` の参照進行を支えます。

### 2. データ生成とデータセット

- [make_and_save_data.py](./scripts/make_and_save_data.py)
  `x, y, theta` 形式のデータ生成スクリプトです。

- [make_and_save_data_sincos.py](./scripts/make_and_save_data_sincos.py)
  主力のデータ生成スクリプトです。
  `x, y, c, s` 形式で 1-step 遷移データを作ります。

- [datasets.py](./nhr_lstm_mpc/data/datasets.py)
  CSV を読み込み、
  trajectory 復元、rollout 用 dataset 化、warm-up dataset 化を行います。
  `HistoryWindowDataset` と `LSTMWarmupDataset` が重要です。

- [learning_utils.py](./learning_utils.py)
  seed 固定、train/val 分割、正規化量計算、batch の device 転送など、
  学習スクリプト共通の補助関数をまとめています。

### 3. learned dynamics モデル

- [history_mlp.py](./nhr_lstm_mpc/models/history_mlp.py)
  有限履歴ベースの MLP ダイナミクスモデルです。
  過去の `(cos(theta), sin(theta), u)` を特徴量として使い、
  残差 `delta_x` を予測します。

- [lstm.py](./nhr_lstm_mpc/models/lstm.py)
  LSTM ベースのダイナミクスモデルです。
  warm-up によって hidden state を初期化し、その後 rollout します。
  `delta_x` を予測し、`c, s` の単位円への投影も行います。

- [history.py](./nhr_lstm_mpc/predictors/history.py)
  History MLP checkpoint を読み込み、`numpy` ベースの推論 API を提供します。

- [lstm.py](./nhr_lstm_mpc/predictors/lstm.py)
  LSTM checkpoint を読み込み、warm-up を含む推論 API を提供します。

### 4. 学習スクリプト

- [train_history_mlp.py](./scripts/train_history_mlp.py)
  History MLP の学習スクリプトです。
  rollout loss と circle loss を使います。

- [train_lstm.py](./scripts/train_lstm.py)
  LSTM ダイナミクスの学習スクリプトです。
  state loss, delta loss, heading loss, circle loss を組み合わせています。

- [check_history_rollout.py](./scripts/check_history_rollout.py)
  History MLP の open-loop rollout 評価です。

- [check_lstm_rollout.py](./scripts/check_lstm_rollout.py)
  LSTM の open-loop rollout 評価です。

### 5. learned controller への接続

- [learned_dynamics_wrappers.py](./nhr_lstm_mpc/control/learned_dynamics_wrappers.py)
  learned model を controller が扱える augmented dynamics に変換します。

  - History MLP: 過去状態・過去入力をまとめた `z`
  - LSTM: 現在状態 + hidden state + cell state の `z`

- [control.py](./nhr_lstm_mpc/utils/control.py)
  履歴抽出、warm-up シーケンス構成、augmented state 構築、
  結果 summary 計算、`npz` 保存などの共通関数です。

### 6. controller 実装

- [acados_mpc.py](./nhr_lstm_mpc/control/acados_mpc.py)
  厳密モデル版の acados MPC です。
  `ERK` 積分、`NONLINEAR_LS` cost、`SQP` / `SQP_RTI` を使えます。

- [learned_acados_mpc.py](./nhr_lstm_mpc/control/learned_acados_mpc.py)
  learned dynamics を `l4casadi` 経由で acados に接続する MPC です。
  learned model は離散写像として扱われます。

- [learned_mppi.py](./nhr_lstm_mpc/control/learned_mppi.py)
  MPPI controller 群です。

  - `BaselineMPPIController`
  - `HistoryMPPIController`
  - `LSTMMPPIController`

  現在は mode を `gamma` で切り替えます。

  - `gamma=0.0`: naive MPPI
  - `gamma=1.0`: theory / Williams MPPI

### 7. 閉ループ比較と可視化

- [closed_loop.py](./nhr_lstm_mpc/simulation/closed_loop.py)
  個別 controller の閉ループシミュレーション関数群です。
  `run_*_sim()` がここにまとまっています。

- [compare_control_sim.py](./scripts/compare_control_sim.py)
  複数 controller を同条件で実行し、
  summary 図、XY 図、GIF、JSON summary を保存する比較スクリプトです。

- [run_acados_sim.py](./scripts/run_acados_sim.py)
  acados 系 controller の単独実行用スクリプトです。

- [mppi_check.ipynb](./mppi_check.ipynb)
  MPPI 実装の検証・切り分け用ノートブックです。

## 実装上のポイント

### 1. 位置不変性

learned dynamics は、可能な限り絶対座標 `(x, y)` に依存しないように作っています。
ユニサイクルの理想ダイナミクスは位置ではなく向きと入力に依存するためです。

### 2. 残差予測

学習モデルは絶対状態 `x_next` を直接出すのではなく、
`delta_x = x_next - x_curr` を予測する設計です。

### 3. `cos(theta), sin(theta)` 表現

`theta` 直接表現の角度ラップ問題を避けるため、
主な学習・制御コードは `c, s` を使います。

### 4. raw log と media の分離

シミュレーション本体はまず `npz` を保存し、
図や GIF はそのログから派生的に作る構成です。
これにより、可視化の修正だけなら controller の再実行が不要です。

## 典型的なワークフロー

### 1. 学習データ生成

```bash
python3 scripts/make_and_save_data_sincos.py
```

### 2. History MLP 学習

```bash
python3 scripts/train_history_mlp.py
```

### 3. LSTM 学習

```bash
python3 scripts/train_lstm.py
```

### 4. open-loop rollout 評価

```bash
python3 scripts/check_history_rollout.py
python3 scripts/check_lstm_rollout.py
```

### 5. 参照軌道生成

```bash
python3 scripts/build_track_data.py
```

### 6. controller 比較

```bash
python3 scripts/compare_control_sim.py \
  --controllers baseline_acados baseline_mppi history_mlp_mppi lstm_mppi
```

### 7. MPPI mode の切り替え

```bash
# naive MPPI
python3 scripts/compare_control_sim.py --controllers baseline_mppi --mppi_gamma 0.0

# theory MPPI
python3 scripts/compare_control_sim.py --controllers baseline_mppi --mppi_gamma 1.0
```

### 8. acados solver の切り替え

```bash
python3 scripts/compare_control_sim.py \
  --controllers baseline_acados history_mlp_acados lstm_acados \
  --acados_nlp_solver_type SQP

python3 scripts/compare_control_sim.py \
  --controllers baseline_acados history_mlp_acados lstm_acados \
  --acados_nlp_solver_type SQP_RTI
```

`--use_reference_input` は acados 系 controller の入力目標 `u_ref` を
cost に入れるためのオプションです。
現在の MPPI 実装ではこのフラグは使いません。

## 参照の与え方

現在の比較コードでは、参照進行を 2 つの mode から選べます。

- `time_scroll`
  時刻 `k` に応じて参照 index を機械的に進めます。

- `nearest_waypoint`
  前回 index より後ろへ戻らない前提で、前方局所窓の中から最も近い waypoint を選びます。

`reference_search_window` はこの前方探索窓の大きさです。

## MPPI の現在仕様

[learned_mppi.py](./learned_mppi.py) は、以前の混合サンプリングや colored noise 依存を整理し、
現在は notebook 寄りのシンプルな 2 mode 構成です。

### `gamma=0.0`

naive MPPI です。

- 状態追従 cost
- 入力 effort cost `u^T R u`
- terminal cost

を使います。

### `gamma=1.0`

theory / Williams MPPI です。

- state-only cost
- nominal input に対する cross term `u_nom^T Sigma^{-1} epsilon`

を使います。

## 主な出力

### 学習

- `checkpoints/*.pth`

### 閉ループ比較

- `simulation_logs/*_comparison.npz`
- `simulation_logs/control_comparison_summary.json`
- `simulation_logs/control_comparison_summary.png`
- `simulation_logs/control_tracking_xy.png`
- `simulation_logs/control_tracking.gif`

### 個別 controller のメディア

必要に応じて controller ごとの `png` / `gif` も保存できます。

## 依存ライブラリ

この repo で主に使うライブラリは次です。

- `numpy`
- `pandas`
- `torch`
- `matplotlib`
- `imageio`
- `tqdm`
- `casadi`
- `acados_template`
- `l4casadi`

注意点:

- learned MPPI だけなら `torch` が主です
- acados 系 controller を使うには `casadi`, `acados_template`, `l4casadi` が必要です

## この repo を読む順番

初見で追うなら次の順番が分かりやすいです。

1. [nhr_function.py](./nhr_function.py)
2. [make_and_save_data_sincos.py](./make_and_save_data_sincos.py)
3. [nhr_dataset.py](./nhr_dataset.py)
4. [history_mlp_model.py](./history_mlp_model.py), [lstm_model.py](./lstm_model.py)
5. [train_history_mlp.py](./train_history_mlp.py), [train_lstm.py](./train_lstm.py)
6. [history_predictor.py](./history_predictor.py), [lstm_predictor.py](./lstm_predictor.py)
7. [learned_dynamics_wrappers.py](./learned_dynamics_wrappers.py)
8. [acados_mpc.py](./acados_mpc.py), [learned_acados_mpc.py](./learned_acados_mpc.py)
9. [learned_mppi.py](./learned_mppi.py)
10. [reference_manager.py](./reference_manager.py), [control_simulation.py](./control_simulation.py)
11. [compare_control_sim.py](./compare_control_sim.py)

## 補足

- 実験運用、保存形式、GIF 作成、ログ設計まで含めた実装メモは [CHEATSHEET.md](./CHEATSHEET.md)
- 用語辞典は [CODING_VOCAB.md](./CODING_VOCAB.md)

この README は repo の構成説明に絞っています。
理論の詳細、実装の勘所、理論と実装のズレは上の 2 ファイルに逃がしています。
