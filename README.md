# nhr_lstm_mpc

非ホロノミックなユニサイクル型ロボットを対象に、真のダイナミクスからデータを生成し、History MLP・LSTM・Transformerでダイナミクスを学習し、その学習モデルをMPC/MPPIへ組み込む実験用リポジトリです。

現在は次のcontrollerを実行できます。

- 厳密モデル + acados MPC
- 厳密モデル + MPPI
- History MLP + acados MPC / MPPI
- LSTM + acados MPC / MPPI
- Transformer + MPPI

Transformerのacados MPC接続は未実装です。

## 状態・入力

```text
x = [x, y, cos(theta), sin(theta)]
u = [v, omega]
```

角度を`cos(theta), sin(theta)`で持つことで、`pi`と`-pi`の角度ラップによる不連続を避けています。

```python
x_traj.shape == (T + 1, 4)
u_traj.shape == (T, 2)
```

学習CSVの各行は次の形式です。

```text
x, y, c, s, v, omega, x_next, y_next, c_next, s_next
```

## 全体の流れ

```text
真のユニサイクルダイナミクス
  -> 学習データ生成
  -> 系列データセット化
  -> learned dynamics学習
  -> checkpoint保存
  -> predictor / augmented dynamics化
  -> acados MPCまたはMPPIへ接続
  -> 真のダイナミクスをplantとした閉ループシミュレーション
  -> npz / json / png / gif保存
```

controller内部の予測には厳密モデルまたは学習モデルを使いますが、閉ループのplant更新には真の離散ダイナミクスを使います。

## ディレクトリ構成

```text
nhr_lstm_mpc/
├── nhr_lstm_mpc/                 # 再利用するPythonパッケージ本体
│   ├── dynamics/                 # 真のダイナミクス
│   ├── data/                     # Datasetと軌道復元
│   ├── models/                   # History MLP / LSTM / Transformer
│   ├── predictors/               # checkpoint読込と推論API
│   ├── control/                  # acados MPC / learned MPC / MPPI
│   ├── reference/                # 参照軌道生成・管理
│   ├── simulation/               # 閉ループシミュレーション
│   └── utils/                    # 共通処理
├── scripts/                      # データ生成・学習・評価・比較の入口
├── notebooks/                    # 調査・可視化用Notebook
├── data/                         # 学習データCSV（git管理外。データ生成スクリプトで作成）
├── track_data/                   # 参照軌道CSV
├── checkpoints/                  # 学習済みcheckpoint
├── simulation_logs/              # 閉ループ結果と可視化（git管理外）
├── acados_generated/             # acados / L4CasADi生成物（git管理外）
├── pyproject.toml
├── CHEATSHEET.md
└── CODING_VOCAB.md
```

パッケージ本体はルート直下にあります。リポジトリのルートから、モジュール形式で実行できます。

```bash
python3 -m scripts.train_lstm
```

各スクリプトには直接実行用bootstrapもあるため、次の形式にも対応しています。

```bash
python3 scripts/train_lstm.py
```

## 主要ファイル

### ダイナミクス・データ・モデル

- [`nhr_lstm_mpc/dynamics/unicycle.py`](./nhr_lstm_mpc/dynamics/unicycle.py): Euler、RK4、ZOH、sin/cos状態の離散ダイナミクスと入力系列生成
- [`nhr_lstm_mpc/data/datasets.py`](./nhr_lstm_mpc/data/datasets.py): CSV読込、軌道復元、rollout/warm-up dataset
- [`nhr_lstm_mpc/models/history_mlp.py`](./nhr_lstm_mpc/models/history_mlp.py): 有限履歴を平坦化して使う残差MLP
- [`nhr_lstm_mpc/models/lstm.py`](./nhr_lstm_mpc/models/lstm.py): warm-upでrecurrent stateを初期化するLSTMダイナミクス
- [`nhr_lstm_mpc/models/transformer.py`](./nhr_lstm_mpc/models/transformer.py): 姿勢・入力履歴をtoken化するTransformer Encoder
- [`nhr_lstm_mpc/predictors/`](./nhr_lstm_mpc/predictors): 各checkpointのNumPy推論ラッパ

3モデルとも残差`delta_x`を予測し、現在状態へ加算します。LSTMとTransformerは予測後の`cos(theta), sin(theta)`を単位円へ投影します。

### 制御・シミュレーション

- [`nhr_lstm_mpc/control/acados_mpc.py`](./nhr_lstm_mpc/control/acados_mpc.py): 厳密モデル版acados MPC
- [`nhr_lstm_mpc/control/learned_acados_mpc.py`](./nhr_lstm_mpc/control/learned_acados_mpc.py): L4CasADi経由のlearned dynamics MPC
- [`nhr_lstm_mpc/control/learned_dynamics_wrappers.py`](./nhr_lstm_mpc/control/learned_dynamics_wrappers.py): History MLP/LSTMを拡張状態の離散系へ変換
- [`nhr_lstm_mpc/control/learned_mppi.py`](./nhr_lstm_mpc/control/learned_mppi.py): 厳密モデル・History MLP・LSTM・Transformer用MPPI
- [`nhr_lstm_mpc/simulation/closed_loop.py`](./nhr_lstm_mpc/simulation/closed_loop.py): controllerごとの閉ループ実行関数
- [`scripts/compare_control_sim.py`](./scripts/compare_control_sim.py): controller比較、集計、図・GIF保存

## 必要な環境

`pyproject.toml`には基本的なPython依存を記載しています。

```text
Python >= 3.10
NumPy / pandas / PyTorch / Matplotlib / tqdm
```

比較スクリプトのGIF生成には`imageio`も必要です。

acados系controllerには、Python依存とは別にCasADi、acados、`acados_template`が必要です。learned acados MPCではさらにL4CasADiとC/C++ビルド環境が必要です。これらが利用できない場合でも、MPPI系controllerはPyTorchで実行できます。

## 学習

コマンドはリポジトリのルートで実行します。

### データ生成

```bash
python3 -m scripts.make_and_save_data_sincos
```

デフォルトでは`data/nhr_sincos_dataset.csv`へ保存します。

### History MLP

```bash
python3 -m scripts.train_history_mlp
```

保存先は`checkpoints/history_mlp_model.pth`です。

### LSTM

```bash
python3 -m scripts.train_lstm
```

保存先は`checkpoints/lstm_model.pth`です。

### Transformer

```bash
python3 -m scripts.train_transformer \
  --csv_file ./data/nhr_sincos_dataset.csv \
  --save_path ./checkpoints/transformer_model.pth \
  --max_epochs 100
```

同梱のTransformer checkpoint（`checkpoints/transformer_model.pth`）の設定:

```text
history_steps   = 5
d_model         = 128
nhead           = 4
num_layers      = 2
dim_feedforward = 256
dropout         = 0.0
best_val        = 1.2078845e-06
```

Transformerのrollout学習は予測ステップごとにEncoderを再評価するため、CPUでは時間がかかります。CUDAが利用できる場合、学習スクリプトは自動的にGPUを使用します。

## Open-loop rollout評価

History MLPとLSTMには評価スクリプトがあります。

```bash
python3 -m scripts.check_history_rollout
python3 -m scripts.check_lstm_rollout
```

Transformer専用の評価スクリプトは現在未実装ですが、`TransformerPredictor.predict_rollout()`は利用できます。

## 閉ループシミュレーション

### デフォルト比較

```bash
python3 -m scripts.compare_control_sim
```

デフォルトでは次を実行します。Transformerは明示指定した場合のみ実行されます。

```text
baseline_acados
baseline_mppi
history_mlp_acados
history_mlp_mppi
lstm_acados
lstm_mppi
```

### Transformer + naive MPPIを1周

`--max_steps`を指定しなければ、デフォルトの`--num_laps 1`により1周します。

```bash
python3 -m scripts.compare_control_sim \
  --controllers transformer_mppi \
  --transformer_checkpoint ./checkpoints/transformer_model.pth \
  --mppi_gamma 0.0 \
  --save_prefix ./simulation_logs/transformer_mppi \
  --summary_path ./simulation_logs/transformer_mppi/summary.json
```

短い動作確認では`--max_steps`を付けます。

```bash
python3 -m scripts.compare_control_sim \
  --controllers transformer_mppi \
  --max_steps 20 \
  --show_progress
```

参照進行は次の2方式です。

```text
--reference_mode time_scroll
--reference_mode nearest_waypoint
```

## MPPIの2モード

`--mppi_gamma`は連続的な混合係数ではなく、現在はアルゴリズムモードの選択に使います。

### Naiveモード

```bash
--mppi_gamma 0.0
```

追従コストと通常の入力コスト`(u - u_target)^T R (u - u_target)`からサンプル重みを計算し、clip後の入力変化を重み付き平均します。デフォルトはこちらです。

`u_target`は`--use_reference_input`を付けると参照軌道から推定した入力、付けなければゼロです。このフラグはacados MPCとMPPIの両方に同じ意味で効きます。

### Williamsモード

```bash
--mppi_gamma 1.0
```

加法Gaussian制御ノイズ`Sigma = diag(noise_sigma^2)`と受動分布`N(u_target, Sigma)`を仮定し、サンプルコストを次のようにします。

```text
S = (状態の追従コスト) + lambda * sum_t (u_nom_t - u_target_t)^T Sigma^(-1) eps_t
```

第2項はimportance samplingの尤度比から出るcross termです。これはnominalに`R_theory = lambda * Sigma^(-1)`の入力コストを課すことと等価なので、`--R_diag`はこのモードでは使われません。既定値（`lambda=1`, `sigma_v=0.12`）では`R_theory`のv成分が約69になり、naiveモードの`R`よりはるかに大きい点に注意してください。`u_target=0`のままだとnominalが強くゼロ側へ引かれるため、`--use_reference_input`との併用を推奨します。

入力上下限制約のためにサンプルをhard clipしているので、`eps`にはclip後の実効摂動`clip(u_nom + eps) - u_nom`を使います。この場合、サンプリング分布は制約なしGaussian MPPIの導出とは完全には一致しません。現在のWilliamsモードは「標準的なWilliams型MPPIを有界入力へ実用的に適用したもの」と位置づけます。

Transformer + Williamsモードを1周実行する例:

```bash
python3 -m scripts.compare_control_sim \
  --controllers transformer_mppi \
  --transformer_checkpoint ./checkpoints/transformer_model.pth \
  --mppi_gamma 1.0 \
  --use_reference_input \
  --save_prefix ./simulation_logs/transformer_mppi_williams \
  --summary_path ./simulation_logs/transformer_mppi_williams/summary.json
```

主要オプション:

```text
--mppi_num_samples
--mppi_num_iterations
--mppi_temperature
--mppi_noise_sigma_v
--mppi_noise_sigma_omega
--mppi_seed
--mppi_device
```

## 参考結果

同梱のcheckpointで参照軌道を1周（357ステップ、`dt = 0.05 s`）したときの値です。MPPIは既定パラメータで、Williamsモードは`--use_reference_input`付き、GPUはRTX 4050 Laptopです。

| モデル | 制御器 | XY RMSE | 1ステップの平均計算時間 |
|---|---|---:|---:|
| 厳密 | acados MPC | 0.018 m | 0.1 ms |
| 厳密 | MPPI（naive） | 0.025 m | 32 ms |
| 厳密 | MPPI（Williams） | 0.028 m | 17 ms |
| History MLP | acados MPC | 0.038 m | 12 ms |
| History MLP | MPPI（naive） | 0.026 m | 168 ms |
| History MLP | MPPI（Williams） | 0.029 m | 84 ms |
| LSTM | acados MPC | 0.020 m | 303 ms |
| LSTM | MPPI（naive） | 0.025 m | 240 ms |
| LSTM | MPPI（Williams） | 0.028 m | 125 ms |
| Transformer | MPPI（naive） | 0.023 m | 1031 ms |
| Transformer | MPPI（Williams） | 0.028 m | 756 ms |

- WilliamsモードはnaiveモードよりRMSEがわずかに大きい一方、入力の変化量は5〜10倍小さく、滑らかです。
- History MLP + acados MPCは入力が振動しやすい傾向があります。
- 制御周期50 ms以内に収まるのは、厳密モデルの2つとHistory MLP + acados MPCです。

## 出力

```text
<save_prefix>/
├── *_comparison.npz
├── control_comparison_summary.png
├── control_tracking_xy.png
├── control_tracking.gif
└── individual_media/
```

summary JSONには`rmse_xy`、`success_ratio`、`mean_solve_time`を保存します。

## 既知の注意点

- TransformerはMPPIのみ対応し、acados/L4CasADi接続は未実装です。
- L4CasADiに渡すモデルでは、`x[..., i] = ...`のようなin-placeのスライス代入を使わないでください。L4CasADiがヤコビアンをトレースする過程（`make_fx(functionalize(vmap(jacrev(model))))`）で、forward値は正しいままヤコビアンだけが壊れ、acados MPCが誤った勾配で最適化して破綻します。`AcadosLearnedMPC`はソルバ生成時にL4CasADiのヤコビアンをtorch autogradと照合し、一致しなければ`RuntimeError`を出します。
- Williamsモードのhard clippingは、制約なしGaussian MPPIの理論仮定から外れます。
- `success_ratio`は主にsolver出力が有限であることを表し、良好な追従性能を保証しません。
- `--max_steps`を省略すると`num_laps`分を実行します。デフォルトは1周です。
- MPPIは大量のtrajectoryを反復rolloutするため、特にTransformerではGPUを推奨します。
- Matplotlibの`Axes3D`、pandasの`numexpr`/`bottleneck`、PyTorchのnested tensorに関する警告は、通常は2D閉ループシミュレーションを停止させるエラーではありません。
- 生成物は`acados_generated/`、`checkpoints/`、`simulation_logs/`に置きます。

## 補助資料

- [`AI_MODULE_GUIDE.md`](./AI_MODULE_GUIDE.md): AIにコードを書かせる前提で、どの部品をどう頼み、どう検収するかの教材
- [`CHEATSHEET.md`](./CHEATSHEET.md): 数学、shape、学習、MPC/MPPI実装の詳しい解説
- [`CODING_VOCAB.md`](./CODING_VOCAB.md): コードを読むための用語集
- [`notebooks/mppi_check.ipynb`](./notebooks/mppi_check.ipynb): MPPI検証Notebook
- [`notebooks/track_builder_demo.ipynb`](./notebooks/track_builder_demo.ipynb): 参照軌道生成デモ
