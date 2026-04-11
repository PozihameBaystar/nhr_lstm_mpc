# nhr_lstm_mpc

非ホロノミックロボット（ユニサイクル）を題材に、**機械学習によるシステム同定と MPC/MPPI 制御**を実装・比較するリポジトリです。

実装時の定番パターンは [CHEATSHEET.md](CHEATSHEET.md) にまとめています。

## 概要

状態表現に `(x, y, cos θ, sin θ)` を使い、角度の不連続性を回避しています。

| モデル | 特徴 |
|---|---|
| `HistoryMLPModel` | 有限履歴の `(cos θ, sin θ, u)` を特徴量として残差 `Δx` を予測する MLP |
| `LSTMDynamicsModel` | `(cos θ, sin θ, u)` を LSTM に通し、スキップコネクション付きで残差 `Δx` を予測 |

いずれも **位置不変性** を考慮した設計で、絶対座標 `(x, y)` をゲートや特徴量に使わず、実座標外への汎化を担保しています。

| コントローラ | 最適化 | 勾配 |
|---|---|---|
| `AcadosNHRMPC` | 厳密モデルを使った SQP ベースライン | 解析的 |
| `AcadosLearnedMPC` | 学習モデルを `l4casadi` 経由で acados に組み込む SQP | NN ヤコビアン |
| `LSTMMPPIController` | 学習モデルを使ったサンプリングベース最適化 | 不要 |
| `HistoryMPPIController` | 同上（HistoryMLP 版） | 不要 |

## Current Scope

- 非ホロノミックロボットの離散時間状態遷移関数（Euler / RK4 / ZOH / sincos）
- 学習用の状態遷移データ生成（バランスの良い入力励振）
- `(x, y, cos θ, sin θ)` 形式の系列データセット
- LSTM モデルと有限履歴 MLP モデルの学習（rollout loss）
- 学習済みモデルの open-loop rollout 評価
- 参照軌道生成（直線・円弧・クロソイドの組み合わせ、複数周回対応）
- 学習モデルを使う acados SQP コントローラ
- 学習モデルを使う MPPI コントローラ
- 厳密モデルを使った acados MPC ベースライン

## Remaining Files

- `nhr_function.py`
  非ホロノミックロボットの状態遷移関数と入力軌道生成関数です。

- `make_and_save_data.py`
  `x, y, theta` 状態の教師データを生成します。

- `make_and_save_data_sincos.py`
  `x, y, cos(theta), sin(theta)` 状態の教師データを生成します。

- `nhr_dataset.py`
  CSV を読み込み、1-step 学習や系列学習に使いやすい形へ変換します。
  `load_sincos_trajectories()` は LSTM 学習用の系列分割でもそのまま使えます。
  `LSTMWarmupDataset` と `HistoryWindowDataset` も入っています。

- `learning_utils.py`
  train/val 分割、正規化量計算、seed 固定などの共通処理です。

- `lstm_model.py`
  warm-up と rollout を明示的に扱う LSTM ベースのダイナミクスモデルです。

- `history_mlp_model.py`
  有限履歴の拡張状態を入力にする MLP ベースのダイナミクスモデルです。

- `train_lstm.py`
  LSTM モデルを学習して checkpoint を保存します。

- `train_history_mlp.py`
  有限履歴 MLP モデルを学習して checkpoint を保存します。

- `lstm_predictor.py`
  学習済み LSTM モデルの推論ラッパです。

- `history_predictor.py`
  学習済み有限履歴 MLP モデルの推論ラッパです。

- `check_lstm_rollout.py`
  LSTM モデルの open-loop rollout を評価します。

- `check_history_rollout.py`
  有限履歴 MLP モデルの open-loop rollout を評価します。

- `learned_dynamics_wrappers.py`
  学習済みモデルを acados 用の augmented discrete dynamics に変換する PyTorch ラッパです。

- `learned_acados_mpc.py`
  `l4casadi` 経由で learned dynamics を `acados` の離散モデルとして使う MPC 実装です。

- `learned_mppi.py`
  learned dynamics を batched rollout しながらサンプリングベースで最適化する MPPI 実装です。

- `control_simulation.py`
  baseline / history MLP / LSTM の acados / MPPI 閉ループシミュレーション関数です。

- `compare_control_sim.py`
  複数の controller を同条件で走らせて性能比較と可視化を行います。

- `track_builder.py`
  参照経路を組み立てるためのトラックビルダです。

- `build_track_data.py`
  参照経路を CSV として保存するサンプルスクリプトです。

- `reference_manager.py`
  参照軌道の読み込みと、参照入力の推定を行います。`num_laps` で複数周回に対応しています。

- `acados_mpc.py`
  厳密な非ホロノミックモデルを使った acados MPC のベースライン実装です。

- `run_acados_sim.py`
  参照軌道追従シミュレーションの実行例です。

- `data_checker.ipynb`
  データセット確認用ノートブックです。

- `track_builder_demo.ipynb`
  参照軌道生成確認用ノートブックです。

- `CHEATSHEET.md`
  実装時の定番パターンをまとめたチートシートです。

- `CODING_VOCAB.md`
  コード内で使う用語・命名規則をまとめたドキュメントです。

## Directory Layout

```text
nhr_lstm_mpc/
├── data/
├── track_data/
├── checkpoints/
├── simulation_logs/
├── acados_mpc.py
├── build_track_data.py
├── check_history_rollout.py
├── check_lstm_rollout.py
├── compare_control_sim.py
├── control_simulation.py
├── history_mlp_model.py
├── history_predictor.py
├── learning_utils.py
├── learned_acados_mpc.py
├── learned_mppi.py
├── learned_dynamics_wrappers.py
├── learned_control_utils.py
├── lstm_model.py
├── lstm_predictor.py
├── make_and_save_data.py
├── make_and_save_data_sincos.py
├── nhr_dataset.py
├── nhr_function.py
├── reference_manager.py
├── run_acados_sim.py
├── train_history_mlp.py
├── train_lstm.py
├── track_builder.py
├── utils.py
├── data_checker.ipynb
├── track_builder_demo.ipynb
├── CHEATSHEET.md
└── CODING_VOCAB.md
```

## How To Run

### 1. データ生成

```bash
python3 make_and_save_data_sincos.py
```

### 2. 有限履歴 MLP を学習

```bash
python3 train_history_mlp.py
```

### 3. LSTM を学習

```bash
python3 train_lstm.py
```

### 4. rollout 評価

```bash
python3 check_history_rollout.py
python3 check_lstm_rollout.py
```

### 5. 閉ループ比較（1周）

```bash
python3 compare_control_sim.py --controllers baseline_acados history_mlp_mppi
```

### 6. 複数周回

```bash
python3 compare_control_sim.py \
  --controllers baseline_acados history_mlp_mppi lstm_mppi \
  --num_laps 3
```

### 7. acados と MPPI をフルで比較

```bash
python3 compare_control_sim.py \
  --controllers baseline_acados history_mlp_acados history_mlp_mppi lstm_acados lstm_mppi \
  --num_laps 2 \
  --mppi_num_samples 256 \
  --mppi_num_iterations 4
```

保存先は `simulation_logs/` 配下で、`*.json`, `*.npz`, `*.png`, `*.gif` が出力されます。

## アーキテクチャの設計方針

### 位置不変性

ユニサイクルの真の動力学 `Δx = f(cos θ, sin θ, v, ω)` は絶対座標 `(x, y)` に依存しません。
学習モデルの入力特徴量・ゲート入力から `(x, y)` を除外することで、学習データの位置範囲外でも汎化します。

### LSTM のスキップコネクション

LSTM ヘッドの入力に `(cos θ, sin θ, u)` を直接つなぐスキップコネクションを追加しています。
Markov 系では hidden state `h` が余分な情報を持たない場合でも `(cos θ, sin θ, u)` から正確に `Δx` を予測できます。
`h` は過去文脈の補正項として機能します。

### 残差予測と delta_std

絶対状態 `x_next` ではなく残差 `Δx = x_next - x_curr` を予測します。
正規化スケールには絶対座標の std ではなく、状態変化量の std (`delta_std`) を使います。

## Notes

- 主状態表現は `(x, y, cos θ, sin θ)` を使います（角度の不連続性を回避）
- `checkpoints/` と `simulation_logs/` は `.gitkeep` のみ管理。重みや結果は含みません
- acados SQP の QP ソルバーには Levenberg-Marquardt 正則化 (`1e-4`) を適用しています
- MPPI は勾配不要なため、学習モデルの非線形性に対してロバストです
