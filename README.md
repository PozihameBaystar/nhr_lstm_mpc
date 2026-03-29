# nhr_lstm_mpc

非ホロノミックロボットのデータ生成と参照軌道生成を行い、今後 LSTM ベースのシステム同定と MPC シミュレーションにつなげるための作業ディレクトリです。

旧 Deep Koopman / fixed-lift Koopman の学習・推論・評価コードは、方針変更に合わせて一度整理しています。

## Current Scope

- 非ホロノミックロボットの離散時間状態遷移関数
- 学習用の状態遷移データ生成
- `sin(theta), cos(theta)` 系列データの読込
- 参照軌道の生成
- 参照軌道追従シミュレーションの土台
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

- `track_builder.py`
  参照経路を組み立てるためのトラックビルダです。

- `build_track_data.py`
  参照経路を CSV として保存するサンプルスクリプトです。

- `reference_manager.py`
  参照軌道の読み込みと、参照入力の推定を行います。

- `acados_mpc.py`
  厳密な非ホロノミックモデルを使った acados MPC のベースライン実装です。

- `run_acados_sim.py`
  参照軌道追従シミュレーションの実行例です。

- `data_checker.ipynb`
  データセット確認用ノートブックです。

- `track_builder_demo.ipynb`
  参照軌道生成確認用ノートブックです。

## Directory Layout

```text
nhr_lstm_mpc/
├── data/
├── track_data/
├── checkpoints/
├── simulation_logs/
├── acados_mpc.py
├── build_track_data.py
├── make_and_save_data.py
├── make_and_save_data_sincos.py
├── nhr_dataset.py
├── nhr_function.py
├── reference_manager.py
├── run_acados_sim.py
└── track_builder.py
```

## Next Step Candidates

- `lstm_model.py`
  LSTM ベースのシステムモデル定義

- `train_lstm.py`
  系列データを使った学習スクリプト

- `lstm_predictor.py`
  推論専用ラッパ

- `run_lstm_mpc_sim.py`
  学習済み LSTM モデルを使った MPC シミュレーション

## Notes

- 現状の主状態表現は `x, y, cos(theta), sin(theta)` を想定しています。
- `track_data/` や `data/` は今後もそのまま再利用できます。
- `checkpoints/` と `simulation_logs/` は今後 LSTM 系の成果物置き場として使えます。
