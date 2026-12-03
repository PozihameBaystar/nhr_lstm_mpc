# nhr_lstm_mpc Cheat Sheet

このファイルは、このリポジトリを読むための早見表ではなく、
「この種の制御・学習・シミュレーション repo を自力で作るための実戦チートシート」です。

狙いは 3 つです。

1. 数学の記号とコードの変数を対応付ける
2. 理論がファイル単位でどう実装されているかを一気につなぐ
3. 理論と実装のズレを見抜けるようにする

`CODING_VOCAB.md` は単語帳です。
こちらは「今どこを見ればよいか」「次に何を書くべきか」を素早く判断するための地図です。

## 1. この repo がやっていること

この repo は、非ホロノミックなユニサイクル型ロボットについて、

- 真の離散ダイナミクスを定義する
- そのダイナミクスで教師データを作る
- 学習モデルで 1-step / rollout を近似する
- 学習モデルを MPC / MPPI に載せる
- 厳密モデルベースラインと learned controller を閉ループ比較する

という流れを 1 本でつないでいます。

最短の全体像はこれです。

```text
nhr_function.py
  -> 真の離散ダイナミクス

make_and_save_data_sincos.py
  -> 学習用CSVを生成

nhr_dataset.py
  -> 系列データセット化

train_history_mlp.py / train_lstm.py
  -> 学習して checkpoint 保存

history_predictor.py / lstm_predictor.py
  -> 学習済みモデルの推論ラッパ

learned_dynamics_wrappers.py
  -> learned model を augmented dynamics に変換

acados_mpc.py / learned_acados_mpc.py / learned_mppi.py
  -> controller 実装

control_simulation.py / compare_control_sim.py
  -> 閉ループ比較と可視化
```

## 2. 最重要の状態・入力・shape

この repo で最重要なのは状態表現です。

### 2.1 状態

主状態は

```python
x = [x, y, c, s]
```

です。ここで

- `x`, `y`: 平面位置
- `c = cos(theta)`
- `s = sin(theta)`

です。

角度 `theta` を直接持たず `cos(theta), sin(theta)` を持つ理由は、

- `theta = pi` と `theta = -pi` の不連続を避けたい
- NN が角度ラップを学習しなくて済む
- 微分や補間が滑らかになる

からです。

### 2.2 入力

```python
u = [v, omega]
```

- `v`: 並進速度
- `omega`: 角速度

### 2.3 軌道 shape

```python
x_traj.shape == (T + 1, 4)
u_traj.shape == (T, 2)
```

入力は区間ごとに 1 つ、状態は始点を含むので 1 つ多いです。

### 2.4 学習用 batch shape

History MLP:

```python
x_hist.shape   == (B, L, 4)
u_hist.shape   == (B, L - 1, 2)
u_roll.shape   == (B, H, 2)
x_target.shape == (B, H, 4)
```

LSTM:

```python
x_warm.shape   == (B, W, 4)
u_warm.shape   == (B, W, 2)
x0.shape       == (B, 4)
u_roll.shape   == (B, H, 2)
x_target.shape == (B, H, 4)
```

閉ループログ:

```python
x_log.shape       == (N + 1, 4)
x_ref_log.shape   == (N + 1, 4)
u_log.shape       == (N, 2)
err_log.shape     == (N, 2)
ref_index_log.shape == (N + 1,)
```

## 3. 数学の土台: ユニサイクルのダイナミクス

### 3.1 連続時間モデル

角度状態なら

```math
\dot x = v \cos\theta,\quad
\dot y = v \sin\theta,\quad
\dot\theta = \omega
```

です。

`cos-sin` 状態なら

```math
\dot x = vc,\quad
\dot y = vs,\quad
\dot c = -\omega s,\quad
\dot s = \omega c
```

です。

これが [nhr_function.py](./nhr_function.py) と [acados_mpc.py](./acados_mpc.py) のベースになっています。

### 3.2 離散化

この repo には複数の離散化が入っています。

- Euler
- RK4
- ZOH
- `sinc/cosc` を使う `cos-sin` 離散化

実際の学習とベースラインで主に使うのは

- `ss_disc_sincos_nhr`

です。

`z = omega * dt` と置くと、

```math
x_{k+1} = x_k + v_k dt (\mathrm{sinc}(z)c_k - \mathrm{cosc}(z)s_k)
```

```math
y_{k+1} = y_k + v_k dt (\mathrm{sinc}(z)s_k + \mathrm{cosc}(z)c_k)
```

```math
\begin{bmatrix}c_{k+1}\\ s_{k+1}\end{bmatrix}
=
\begin{bmatrix}\cos z & -\sin z\\ \sin z & \cos z\end{bmatrix}
\begin{bmatrix}c_k\\ s_k\end{bmatrix}
```

で更新します。

この形の利点は、

- `omega` が小さいときも安定
- `theta` を経由しない
- `cos-sin` 状態を直接保てる

ことです。

## 4. なぜ `cos(theta), sin(theta)` を使うのか

### 4.1 理由

角度 `theta` をそのまま学習・最適化に使うと、

- `pi` と `-pi` の境界で不連続
- NN の損失が急に大きくなる
- 線形近似や補間が破綻しやすい

という問題があります。

`(c, s)` を使えば方向は単位円上の点なので連続です。

### 4.2 `theta` 誤差との関係

参照方向 `(c_r, s_r)` に対して

```math
(c-c_r)^2 + (s-s_r)^2 = 2 - 2\cos(e_\theta)
```

で、`e_theta` が小さいとき

```math
2 - 2\cos(e_\theta) \approx e_\theta^2
```

です。

つまり、`(c, s)` の二乗誤差は小角では角度誤差二乗にほぼ等価です。

ただし完全一致ではありません。

ここが「理論と実装のズレ」の 1 つです。

## 5. データ生成の考え方

### 5.1 何を生成しているか

[make_and_save_data_sincos.py](./make_and_save_data_sincos.py) は

```python
[x, y, c, s, v, omega, x_next, y_next, c_next, s_next]
```

の 1-step 遷移を大量に作ります。

### 5.2 なぜランダムウォークではなく `make_twist_balanced` なのか

単純な白色ノイズ入力やランダムウォークだけだと、

- 制御空間の境界付近を十分に踏まない
- 曲率の高い運動が不足する
- 入力系列が不自然に偏る

ので、モデルが「普段見ない入力」に弱くなります。

`make_twist_balanced` は、

- 内部領域だけでなく入力境界も踏む
- 加速度制約を守る
- 切り替えイベントを意図的に入れる
- 平滑化で不自然なギザギザを抑える

という識別用入力列になっています。

制御工学で言うと「十分な励振」を与えるための工夫です。

### 5.3 初期状態の考え方

初期位置 `(x, y)` と姿勢は episode ごとにランダムです。
これは「位置不変なダイナミクス」を学習させるためにも重要です。

もし特定の位置付近しかデータがなければ、モデルは位置依存の擬似相関を拾います。

## 6. 学習データセットの切り方

[nhr_dataset.py](./nhr_dataset.py) の重要ポイントは、
CSV を単なる 1-step データとして読むだけでなく、
連続した遷移列へ復元してから系列窓を切っていることです。

### 6.1 `load_sincos_trajectories`

CSV の各行は 1-step 遷移ですが、

```math
x_{t+1}^{\text{row }i} = x_t^{\text{row }i+1}
```

が成り立つ限り、同じ trajectory に属しているとみなします。

この continuity 判定で episode を復元しています。

### 6.2 `HistoryWindowDataset`

有限履歴 MLP 用です。

- 過去 `L` 個の状態
- 過去 `L-1` 個の入力
- 未来 `H` 個の入力列

から rollout 教師を作ります。

### 6.3 `LSTMWarmupDataset`

LSTM 用です。

- warm-up 区間 `W`
- その後の rollout 区間 `H`

を切り出します。

LSTM は hidden state を直接教師にできないので、
実測系列で `h, c` を温めてから rollout を学習します。

## 7. 学習モデルの設計思想

### 7.1 History MLP

[history_mlp_model.py](./history_mlp_model.py)

入力特徴量は、

- 過去状態の `(c, s)` だけ
- 過去入力 `u`
- 現在入力 `u_t`

です。

絶対位置 `(x, y)` は特徴量に入れません。

理由は、ユニサイクルの理想ダイナミクスは位置不変だからです。

```math
\Delta x_t = f(c_t, s_t, u_t, \text{history})
```

であり、`x_t, y_t` そのものには依存しません。

この設計により、

- 学習領域外の位置でも汎化しやすい
- モデルが不要な座標依存性を覚えにくい

という利点があります。

### 7.2 LSTM Dynamics

[lstm_model.py](./lstm_model.py)

LSTM も同じ思想で、

- gate 入力には `(c, s, u, h)` を使う
- `(x, y)` は gate に入れない

ようにしています。

さらに head には

- `h_next`
- `(c, s)`
- `u`

をまとめて入れています。

これは「スキップ接続付き residual predictor」です。

意味はこうです。

- Markov 的に十分な場合は `(c, s, u)` だけで次状態変化を出せる
- hidden state `h` は過去文脈の補正項として使う

つまり、LSTM を「何でも hidden state に押し込む箱」にしていません。

### 7.3 残差予測

どちらのモデルも絶対状態そのものより、

```math
\Delta x_t = x_{t+1} - x_t
```

を学習する設計です。

残差予測の利点は、

- 1 ステップの出力スケールが小さい
- 学習が安定する
- 物理的にも「現在状態 + 変化量」の方が自然

ことです。

## 8. 正規化と loss

### 8.1 状態・入力正規化

[learning_utils.py](./learning_utils.py) で

- `x_mean`, `x_std`
- `u_mean`, `u_std`

を計算します。

### 8.2 `delta_std`

LSTM では絶対状態の標準偏差 `x_std` とは別に、

```math
\Delta x_t = x_{t+1} - x_t
```

の標準偏差 `delta_std` を使います。

これはかなり重要です。

状態そのもののスケールと、1 ステップ変化量のスケールは全く違います。
`x_std` で `delta` を正規化すると、位置変化の学習が不自然に軽くなります。

### 8.3 History MLP の loss

[train_history_mlp.py](./train_history_mlp.py)

主 loss は

- 正規化された状態 rollout 誤差
- 単位円拘束 `c^2 + s^2 = 1`

です。

### 8.4 LSTM の loss

[train_lstm.py](./train_lstm.py)

LSTM はより強い構成で、

- state loss
- delta loss
- heading loss
- circle loss

を組み合わせています。

特に heading loss は

```math
1 - (c c_r + s s_r)
```

で、方向ベクトルの内積に基づく損失です。

## 9. Predictor と wrapper

### 9.1 Predictor

- [history_predictor.py](./history_predictor.py)
- [lstm_predictor.py](./lstm_predictor.py)

の役割は、

- checkpoint を読む
- `numpy` 入力で使える API にする
- `device` 管理を隠す

ことです。

### 9.2 Augmented dynamics

- [HistoryAugmentedDynamics](./learned_dynamics_wrappers.py)
- [LSTMAugmentedDynamics](./learned_dynamics_wrappers.py)

は、learned model を「制御器が扱いやすい離散ダイナミクス」に変換します。

History MLP では augmented state は

```math
z_t = [x_{t-L+1}, \dots, x_t, u_{t-L+1}, \dots, u_{t-1}]
```

です。

LSTM では

```math
z_t = [x_t, h_t, c_t]
```

です。

制御器側は

```math
z_{t+1} = F(z_t, u_t)
```

という 1 本の離散写像として扱えます。

## 10. acados MPC の見方

### 10.1 ベースライン

[acados_mpc.py](./acados_mpc.py) は厳密モデル版です。

連続時間の `f_expl` を与え、

- cost type: `NONLINEAR_LS`
- Hessian: `GAUSS_NEWTON`
- QP solver: `PARTIAL_CONDENSING_HPIPM`

で OCP を解きます。

### 10.2 learned acados MPC

[learned_acados_mpc.py](./learned_acados_mpc.py) は、
PyTorch モデルを `l4casadi` で CasADi / acados に橋渡ししています。

ここで重要なのは、

- 厳密モデルではなく learned discrete dynamics を使う
- それでも cost は `x_ref, u_ref` に対する least squares
- z の一部だけを「現在状態」として cost に使う

ことです。

もう一つの落とし穴として、L4CasADi はヤコビアンを
`make_fx(functionalize(vmap(jacrev(model))))` でトレースして作ります。
model 内に `x_out[..., 2] = c / norm` のような in-place のスライス代入があると、
**forward 値は正しいのにヤコビアンだけが壊れる**ことがあります。
以前の `LSTMDynamicsModel._project_orientation` がまさにこれで、ヤコビアンの x 位置の行に
sinθ の行の微分がそのまま入っていました (c, s の行も破損)。acados はこの誤った勾配で最適化し、
入力の bang-bang と QP の `ACADOS_MINSTEP` を引き起こしていました。
最小再現 (LSTM も L4CasADi も不要。`torch 2.8.0.dev20250411` で確認):

```python
import torch
from torch.func import jacrev, vmap, functionalize

def proj_inplace(x):                      # 修正前と同じ書き方
    c, s = x[..., 2], x[..., 3]
    r = torch.sqrt(c * c + s * s)
    out = x.clone()
    out[..., 2] = c / r
    out[..., 3] = s / r
    return out

x = torch.tensor([[10.0, 20.0, 0.6, 0.8]])
J = lambda a: vmap(jacrev(proj_inplace))(a[:, None])[:, 0]   # L4CasADi と同じ組み方
print(jacrev(proj_inplace)(x[0]))                                         # 正しい
print(functionalize(J, remove="mutations_and_views")(x)[0, :, 0, :])      # 壊れる
# 正しい:  x 行 = [1, 0, 0, 0],          c,s 行 = [[0.64, -0.48], [-0.48, 0.36]]
# 壊れる:  x 行 = [0, 0, -0.48, 0.36] (= s 行),  c,s 行 = 単位行列 (上書き前のコピーの微分)
```

`jacrev` 単体、`vmap(jacrev)`、`make_fx(vmap(jacrev))` では正しく、`functionalize` を通した時点で壊れます。

今は `torch.cat` による out-of-place 実装にしてあり、`AcadosLearnedMPC` の生成時に
L4CasADi のヤコビアンを torch autograd と照合するチェック (`_verify_l4casadi_jacobian`) が走ります。

### 10.3 warm start

acados は前回解を 1 ステップ左シフトして初期化します。

これは receding horizon の定石です。

良い warm start は、

- 反復回数を減らす
- SQP の収束を安定化する
- solve time のばらつきを減らす

効果があります。

## 11. MPPI の見方

[learned_mppi.py](./learned_mppi.py) は、この repo のもう一つの柱です。

### 11.1 nominal とは何か

MPPI が内部に持つ「現在の最良入力列」が nominal です。

```math
\bar U = [\bar u_0,\bar u_1,\dots,\bar u_{N-1}]
```

各サンプルは

```math
U^{(k)} = \bar U + E^{(k)}
```

で作ります。

### 11.2 naive MPPI (`gamma=0`)

今の repo では、

```math
J^{(k)} =
\sum_{t=0}^{N-1}
\left[
(x_t^{(k)}-x_t^{\mathrm{ref}})^T Q (x_t^{(k)}-x_t^{\mathrm{ref}})
+
(u_t^{(k)}-u_t^{\mathrm{tgt}})^T R (u_t^{(k)}-u_t^{\mathrm{tgt}})
\right]
+
(x_N^{(k)}-x_N^{\mathrm{ref}})^T Q_f (x_N^{(k)}-x_N^{\mathrm{ref}})
```

です。`u^tgt` は `--use_reference_input` を付けたとき参照入力、付けないときゼロです (acados MPC と同じ扱い)。

重みは

```math
w_k \propto \exp\left(-\frac{J^{(k)} - \beta}{\lambda}\right)
```

で、更新は

```math
\bar U \leftarrow \bar U + \sum_k w_k (U^{(k)} - \bar U)
```

です。

これは notebook の naive 実装に合わせた、実務寄りの形です。

### 11.3 theory MPPI (`gamma=1`)

Williams 系の理論モードでは、

- state-only cost
- cross term `lambda (u - u_tgt)^T Sigma^{-1} epsilon`

を使います。

```math
S^{(k)} =
\sum_t q(x_t^{(k)}) + \phi(x_N^{(k)})
+
\lambda \sum_t (\bar u_t - u_t^{\mathrm{tgt}})^T \Sigma^{-1}\epsilon_t^{(k)}
```

受動分布を $p = \mathcal N(u^{\mathrm{tgt}}, \Sigma)$、サンプリング分布を $q = \mathcal N(\bar u, \Sigma)$ とすると、

```math
\frac{p(\bar u + \epsilon)}{q(\bar u + \epsilon)}
= \exp\left(
-(\bar u - u^{\mathrm{tgt}})^T \Sigma^{-1}\epsilon
-\tfrac12 (\bar u - u^{\mathrm{tgt}})^T \Sigma^{-1}(\bar u - u^{\mathrm{tgt}})
\right)
```

なので、cross term は尤度比そのものです。第2項はサンプル間で定数なので softmax で消えます。
つまり nominal に $R_{\mathrm{theory}} = \lambda \Sigma^{-1}$ の入力コストを課すことと等価で、ユーザー指定の $R$ は使いません。

注意: ここに $\tfrac12 v^T R_{\mathrm{theory}} v$ ($v = \bar u + \epsilon$) を**さらに**足すと、
展開した $\bar u^T R_{\mathrm{theory}} \epsilon$ が cross term と重複し、余計な $\tfrac12 \epsilon^T R_{\mathrm{theory}} \epsilon$ も入ります
(以前の実装はこの形になっていました)。

入力 clip があるため、実装では $\epsilon$ に clip 後の実効摂動 $\mathrm{clip}(\bar u + \epsilon) - \bar u$ を使います。
更新は

```math
\bar U \leftarrow \bar U + \sum_k w_k E^{(k)}_{\mathrm{eff}}
```

です。

### 11.4 なぜ naive の方が強いことがあるのか

理論版は美しいですが、実装では次の要因に弱いです。

- 有限サンプル
- 制御入力 clipping
- learned dynamics のモデル誤差
- 参照の進め方のズレ
- 入力二次コストがないため、実務上の入力の暴れを抑えにくい
- 逆に $R_{\mathrm{theory}} = \lambda\Sigma^{-1}$ はノイズを小さくすると非常に大きくなり、`u_tgt = 0` だと nominal がゼロ側へ強く引かれて追従が遅れる

そのため、この repo のような learned dynamics つきの追従問題では、
naive の方が閉ループ性能で勝つことは珍しくありません。

## 12. 参照軌道の扱い

### 12.1 参照生成

[track_builder.py](./track_builder.py) は、

- 直線
- 円弧
- クロソイド

をつないでトラックを作るクラスです。

[build_track_data.py](./build_track_data.py) は、それを CSV 化します。

### 12.2 `ReferenceManager`

[reference_manager.py](./reference_manager.py) は、

- `track_data.csv` を読む
- `U_ref` を差分から推定する
- horizon 窓を返す
- 近い waypoint を探す

役割を持ちます。

### 12.3 参照の進め方

現在の比較では 2 モードあります。

- `time_scroll`
  時刻 `k` に応じて参照を強制的に進める
- `nearest_waypoint`
  前回 index より前には戻らず、前方の局所窓で一番近い waypoint を選ぶ

理論 MPPI はこの違いにかなり敏感です。

「理論は同じなのに性能が違う」場合、まずここを疑ってください。

## 13. 閉ループ比較の流れ

[control_simulation.py](./control_simulation.py) が 1 controller 分の closed-loop を実行し、
[compare_control_sim.py](./compare_control_sim.py) が複数 controller を横比較します。

保存される典型的なものは、

- `*.npz`: 生ログ
- `*.json`: summary
- `*.png`: 図
- `*.gif`: アニメーション

です。

## 14. 典型的なコマンド

### 14.1 学習データ生成

```bash
python3 scripts/make_and_save_data_sincos.py
```

### 14.2 History MLP 学習

```bash
python3 scripts/train_history_mlp.py
```

### 14.3 LSTM 学習

```bash
python3 scripts/train_lstm.py
```

### 14.4 rollout 評価

```bash
python3 scripts/check_history_rollout.py
python3 scripts/check_lstm_rollout.py
```

### 14.5 controller 比較

```bash
python3 scripts/compare_control_sim.py \
  --controllers baseline_acados baseline_mppi history_mlp_mppi lstm_mppi
```

### 14.6 MPPI の mode 切替

```bash
# naive
python3 scripts/compare_control_sim.py --controllers baseline_mppi --mppi_gamma 0.0

# theory
python3 scripts/compare_control_sim.py --controllers baseline_mppi --mppi_gamma 1.0
```

## 15. まず見るべきハイパーパラメータ

### 15.1 学習

- `history_steps`
- `warmup_steps`
- `rollout_steps`
- `hidden_dim`
- `head_hidden_dims`
- `state_weight`, `delta_weight`, `heading_weight`, `circle_weight`

### 15.2 MPC / acados

- `horizon`
- `Q`, `R`, `Qf`
- `u_min`, `u_max`
- `SQP` vs `SQP_RTI`

### 15.3 MPPI

- `gamma`
- `num_samples`
- `num_iterations`
- `temperature`
- `noise_sigma`
- `u_min`, `u_max`
- `reference_mode`

## 16. チューニングの原則

### 16.1 `Q`, `R`, `Qf`

- `Q` を上げると追従を強く求める
- `R` を上げると入力の大きさを嫌う
- `Qf` を上げると終端付近の一致を強く求める

### 16.2 horizon

- 長いほど先読みできる
- ただし計算量も増える
- learned model では長すぎる horizon はモデル誤差を積み上げる

### 16.3 MPPI の `temperature`

- 小さい: 最良サンプルに寄る
- 大きい: 重みがなだらかになり安定しやすいが鈍くなる

### 16.4 `noise_sigma`

- 小さすぎる: 探索不足
- 大きすぎる: 飽和サンプルだらけになる

## 17. 理論と実装のズレを疑うポイント

ここがこの repo を読むうえで最も大事です。

### 17.1 角度誤差

理論では `theta` 誤差を使うことが多いですが、
実装では `(c, s)` 誤差を使うことがあります。

小角ではほぼ同じでも、広角では違います。

### 17.2 制約 clipping

理論ではガウス摂動をそのまま仮定していても、
実装では `u_min`, `u_max` でクリップします。

これは proposal 分布を歪めるので、理論通りではありません。

### 17.3 learned model を真のダイナミクスの代わりに使う

理論 MPPI でも、rollout が真モデルでなければ当然誤差が出ます。

### 17.4 finite sample / finite iteration

論文の導出は漸近的でも、
実装は `2000` サンプルや `6` 反復で止めます。

理論に忠実でも、数値的には別物です。

### 17.5 reference の進め方

`time_scroll` と `nearest_waypoint` は別問題です。
controller の差に見えて、実は reference generator の差であることが多いです。

### 17.6 入力コスト

理論版は input quadratic cost を持たないことがあります。
しかし実務では入力抑制が必要です。

だから naive 実装が勝つことがあります。

## 18. 典型的な不具合と見方

### 症状: `omega` が振動する

まず疑うもの:

- `temperature` が小さすぎる
- `noise_sigma_omega` が大きすぎる
- `Q` が弱く `R` が弱い
- reference が time-scroll で先に行きすぎている

### 症状: 後退入力が出る

まず疑うもの:

- `u_min[0] < 0`
- 入力コストが弱い
- 近視眼的に「一旦下がる」が得になる

### 症状: acados が途中で止まる

まず疑うもの:

- 参照 index が進んでいない
- warm start が悪い
- constraints と Q/R がきつすぎる

### 症状: learned controller だけ悪い

まず疑うもの:

- rollout horizon が学習時より長い
- データセットの励振不足
- hidden state warmup が短い
- モデルの位置不変性が壊れている

## 19. この repo をゼロから再実装するなら

最小順序はこれです。

1. 真のユニサイクル離散ダイナミクスを書く
2. 学習用データ生成スクリプトを書く
3. CSV から trajectory を復元する loader を書く
4. rollout 学習できる dataset を書く
5. History MLP か LSTM を 1 つ実装する
6. predictor ラッパを書く
7. 厳密モデル版 MPC を作る
8. learned model 版 MPC か MPPI を作る
9. reference manager を作る
10. 閉ループ比較スクリプトを書く

この順番にすると、各段階で切り分け可能です。

逆に最初から

- learned dynamics
- MPPI
- reference progress
- 可視化
- 複数 controller 比較

を一気に作ると、どこが壊れているか分からなくなります。

## 20. 最後に覚えるべき一文

この repo の本質は、

「位置不変な非ホロノミック離散ダイナミクスを、
系列学習モデルで近似し、
その近似モデルを MPC / MPPI の内部 rollout に使う」

ことです。

この一文を展開したものが、この repo 全体です。

## 21. シミュレーション repo を作るときの「結果の持ち方」

理論だけ分かっていても、実験結果を整理できないとすぐに破綻します。

この種の repo では、結果を次の 3 層に分けるのが定石です。

1. 生ログ
2. 要約指標
3. 可視化成果物

この repo の典型はこうです。

```python
result = {
    "name": "baseline_mppi",
    "x_log": np.asarray(x_log),
    "x_ref_log": np.asarray(x_ref_log),
    "ref_index_log": np.asarray(ref_index_log),
    "u_log": np.asarray(u_log),
    "err_log": np.asarray(err_log),
    "status_log": np.asarray(status_log),
    "solve_times": np.asarray(solve_times),
}
result.update(
    {
        "rmse_xy": rmse_xy,
        "success_ratio": success_ratio,
        "mean_solve_time": mean_solve_time,
    }
)
```

この設計の利点は、

- ログと summary を同じ名前空間で持てる
- plot 関数が `result["x_log"]` のように直接読める
- `np.savez(**result)` にそのまま流し込める
- controller ごとの差し替えが簡単

ことです。

## 22. なぜ `dict` にするのか

複数の配列や指標が出るなら、まず `dict` が基本です。

### 22.1 `dict` が向くケース

- 名前付きで取り回したい
- 配列サイズがそれぞれ違う
- 後でキー追加したい
- plot 関数や保存関数に丸ごと渡したい

例えば、閉ループ結果は tuple より `dict` が圧倒的に楽です。

悪い例:

```python
return x_log, x_ref_log, u_log, err_log, status_log, solve_times
```

この形だと、

- 6 番目が何か毎回覚える必要がある
- 途中で項目を足すと全部壊れる

ので、大きい repo ではつらいです。

良い例:

```python
return {
    "x_log": x_log,
    "x_ref_log": x_ref_log,
    "u_log": u_log,
    "err_log": err_log,
    "status_log": status_log,
    "solve_times": solve_times,
}
```

### 22.2 ただし `npz` を意識する

`dict` なら何でもよいわけではありません。
`np.savez` にきれいに保存したいなら、

- 値はできるだけ `np.ndarray`
- 文字列 list は必要なら `np.asarray(..., dtype=object)` か文字列配列
- 深いネストは避ける

のが実務的です。

つまり、

- 実験の「本体データ」は flat な `dict[str, ndarray]`
- 設定や説明は `json`

に分けるのが扱いやすいです。

## 23. なぜまず `npz` を保存してから画像を作るのか

これはかなり重要な実務テクニックです。

### 23.1 先に生ログを保存する理由

シミュレーションや controller 実行は高コストです。
一方で図や GIF は何度でも作り直したくなります。

したがって、

1. controller を回す
2. 生ログを `npz` に保存する
3. 後から何度でも `npz` を読み込んで図を作る

という分離が基本です。

こうすると、

- プロットだけ直したいときに再シミュレーション不要
- 研究メモとして生データが残る
- compare し直すときに同じ生ログを使える
- 描画コードが壊れても計算結果は失われない

という利点があります。

### 23.2 この repo での流れ

```python
save_closed_loop_result(save_path, **result)
```

で `npz` を保存し、あとで

```python
data = np.load(path)
x_log = data["x_log"]
u_log = data["u_log"]
```

と読む形です。

### 23.3 画像は「派生物」

原則として、

- `npz` は一次成果物
- `png`, `gif`, `json summary` は二次成果物

です。

この考え方を守ると、実験管理が一気に楽になります。

## 24. `csv`, `npz`, `json`, `pth` の使い分け

この repo での使い分けはこう整理すると迷いません。

| 形式 | 何を入れるか | 向いているもの |
| --- | --- | --- |
| `csv` | 行列形式の生データ | 学習データセット、参照軌道 |
| `npz` | 複数配列のまとまり | シミュレーションログ |
| `json` | 軽量な辞書・設定・summary | 指標一覧、メディア一覧 |
| `pth` | PyTorch checkpoint | 学習済みモデル |
| `png` | 静止画 | XY 軌跡、要約図 |
| `gif` | アニメーション | 追従過程の可視化 |

### 24.1 `csv`

人が読める、他ツールに渡しやすい。
ただし配列集合や大量中間結果の保存には向きません。

### 24.2 `npz`

配列保存の主役です。
この repo では実験ログは基本的にこれが正解です。

### 24.3 `json`

例えば次のような情報に向きます。

```python
summary = {
    "controller": "baseline_mppi",
    "rmse_xy": 0.052,
    "success_ratio": 1.0,
    "mean_solve_time": 0.011,
}
```

### 24.4 `pth`

モデル重みだけでなく、設定まで含めて保存します。

```python
torch.save(
    {
        "model_state": model.state_dict(),
        "config": {...},
        "best_val": best_val,
    },
    save_path,
)
```

## 25. ログを集めるときの定石

### 25.1 ループ中は list、最後に `np.asarray`

これは最重要パターンです。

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

理由は、

- ループ中に `np.vstack` し続けると遅い
- list append は安い
- 最後にまとめて配列化すればよい

からです。

### 25.2 `.copy()` を忘れない

状態ベクトル `x` をそのまま append すると、
後で全行が同じ最新値になる事故が起きます。

したがって、

```python
x_log.append(x.copy())
```

が基本です。

### 25.3 参照 index もログする

制御が悪いのか、参照の進め方が悪いのかを切り分けるには

```python
ref_index_log.append(ref_index)
```

が極めて有効です。

## 26. summary 指標は別関数で計算する

閉ループの最後に、

- `rmse_xy`
- `success_ratio`
- `mean_solve_time`

のような要約指標を計算したくなります。

このとき、ループ本体に直接埋め込むより
[learned_control_utils.py](./learned_control_utils.py) のように
別関数へ切り出すと整理しやすいです。

```python
def summarize_closed_loop(x_log, x_ref_log, status_log, solve_times):
    ...
    return {
        "rmse_xy": rmse_xy,
        "success_ratio": success_ratio,
        "mean_solve_time": mean_solve_time,
    }
```

利点は、

- どの controller でも共通で使える
- summary 定義が 1 箇所にまとまる
- 後から指標を足しやすい

ことです。

## 27. 可視化コードの基本構造

可視化は、いきなりアニメーションから作ると大変です。
順番はこうです。

1. まず 1 枚絵を作る
2. 次に summary 図を作る
3. 最後に GIF を作る

### 27.1 1 枚絵

例えば XY 軌跡図では、

- 参照を破線
- controller ごとの軌跡を実線
- `rmse` を legend に入れる
- `set_aspect("equal")`

が定番です。

### 27.2 summary 図

複数 controller を比べるときは、

- XY 軌跡
- 位置誤差ノルム
- solve time
- 要約 bar plot

を 2x2 に並べるとかなり見やすいです。

### 27.3 図生成関数は値を返す

関数内で即 `savefig()` するより、

```python
fig = create_xy_figure(results)
fig.savefig(path)
plt.close(fig)
```

の形の方が再利用性が高いです。

## 28. GIF を作るときの実務パターン

この repo の GIF 生成パターンはかなり実務的です。

### 28.1 基本構造

```python
frames = []
for step in range(0, num_frames, stride):
    fig, ax = plt.subplots(...)
    ...
    frames.append(_figure_to_ndarray(fig))
    plt.close(fig)

imageio.mimsave(gif_path, frames, fps=fps)
```

### 28.2 なぜ `stride` を使うのか

全 step を全部 GIF 化すると、

- フレーム数が多すぎる
- 保存が重い
- 再生も見づらい

ので、

```python
stride=2, 3, 5
```

などで間引くのが実用的です。

### 28.3 なぜ `BytesIO` を使うのか

`matplotlib` の figure を一旦 PNG バイト列にしてから読み戻すと、
フレームをファイルに一枚ずつ保存せずに済みます。

```python
buffer = BytesIO()
fig.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
buffer.seek(0)
image = imageio.imread(buffer)
buffer.close()
```

これは、

- 一時 PNG ファイルを大量に作らない
- 実装が単純
- `imageio` にそのまま渡せる

という利点があります。

### 28.4 `plt.close(fig)` を忘れない

GIF 生成では figure を大量に作るので、

```python
plt.close(fig)
```

を忘れるとメモリを食います。

## 29. 軸範囲を固定する理由

アニメーションでは、毎フレーム軸範囲が変わると非常に見づらいです。

したがって先に

- 全 controller の軌跡
- あるいは参照軌跡

から `xy_limits` を決めて固定します。

これで、

- カメラが暴れない
- controller 間比較がしやすい
- GIF が見やすい

ようになります。

## 30. 実験設定は CLI + 変換関数で扱う

この repo では、

- CLI 引数でスカラーや list を受ける
- それを `build_weight_matrices(args)` のような関数で行列へ変換する

設計にしています。

例えば、

```python
parser.add_argument("--Q_diag", type=float, nargs=4, default=[20, 20, 10, 10])
```

としておいて、

```python
Q = np.diag(np.asarray(args.Q_diag, dtype=np.float64))
```

とすると、

- 実験条件をコマンドラインから簡単に切り替えられる
- ソース内にベタ書きしなくてよい
- shell script 化しやすい

です。

## 31. dispatch を `dict` で書く

複数 controller を切り替えるときに、

```python
if name == ...
elif name == ...
```

を延々書くより、

```python
controller_map = {
    "baseline_mppi": lambda: run_baseline_mppi_sim(...),
    "history_mlp_mppi": lambda: run_history_mppi_sim(...),
}
```

の方が管理しやすいです。

利点は、

- controller を足すとき差分が明確
- 名前検証もしやすい
- UI 層と実行層の分離がきれい

ことです。

## 32. 配列とメタデータは分ける

実験結果には、

- 数値配列
- 文字列名
- 実験条件
- 生成した画像パス

が混ざります。

これを全部 1 個のフォーマットへ突っ込むと扱いにくくなります。

おすすめは次の分離です。

### 32.1 配列本体

`npz`

```python
np.savez(path, x_log=x_log, u_log=u_log, ...)
```

### 32.2 軽量 summary

`json`

```python
json.dump(summary, f, indent=2)
```

### 32.3 モデル

`pth`

### 32.4 画像・動画

`png`, `gif`

この分離を守ると後処理が非常に楽です。

## 33. 後から比較しやすいファイル命名

保存名は一見どうでもよさそうですが、後で効きます。

よい命名の条件は、

- controller 名が入っている
- comparison なのか single run なのか分かる
- summary / xy / gif が区別できる

ことです。

例えばこの repo のように

```text
baseline_mppi_comparison.npz
history_mlp_mppi_comparison.npz
control_comparison_summary.json
control_tracking_xy.png
control_tracking.gif
```

とすると、後から探しやすいです。

## 34. デバッグ時にログすべきもの

制御系 simulation では、最初から次を全部残す方が得です。

- `x_log`
- `x_ref_log`
- `u_log`
- `err_log`
- `solve_times`
- `status_log`
- `ref_index_log`

「今はいらない」と思っても、あとで大抵欲しくなります。

逆に、残していないと再現が困難です。

## 35. よくある設計ミス

### 35.1 生ログを保存せず画像だけ作る

最悪です。
plot を直したいだけなのに controller を再実行する羽目になります。

### 35.2 ログを tuple で返す

要素が増えるとすぐ破綻します。

### 35.3 ループ中に `np.vstack`

遅いです。
まず list に貯めてください。

### 35.4 figure を閉じない

GIF 生成でメモリを食います。

### 35.5 パラメータをソースに散らす

比較実験が回しにくくなります。
CLI と変換関数へ寄せた方がよいです。

### 35.6 summary と raw を混同する

summary は軽量辞書、raw は配列群、と分けてください。

## 36. 「シミュレーションを書く」ときの実務テンプレート

新しい controller を 1 つ追加するときの骨格はこれです。
閉ループ本体 (参照取得 → solve → clip → 真のダイナミクスで更新 → ログ → summary/保存) は
[closed_loop.py](./nhr_lstm_mpc/simulation/closed_loop.py) の `_run_closed_loop` に共通化してあるので、
controller の生成と `solve_fn` だけを書けば済みます。

```python
def run_new_controller_sim(..., use_reference_input=False, ...):
    ref_manager = ReferenceManager(ref_path, dt=control_dt, num_laps=num_laps)
    controller = NewController(...)

    def solve_fn(x_log, u_log, x_ref_window, u_cost_window):
        # x_log[-1] が現在状態. 履歴が必要なモデルは x_log / u_log から切り出す.
        # 戻り値は少なくとも "u0", "status", "solve_time" を持つ dict.
        return controller.solve(x_log[-1], x_ref_window, u_cost_window)

    return _run_closed_loop(
        "new_controller", ref_manager, solve_fn,
        control_dt=control_dt, horizon=horizon, u_min=u_min, u_max=u_max,
        save_path=save_path, max_steps=max_steps, use_reference_input=use_reference_input,
        show_progress=show_progress, reference_mode=reference_mode,
        reference_search_window=reference_search_window,
    )
```

このテンプレートを守ると、

- compare スクリプトに簡単に統合できる
- 可視化関数がそのまま使える
- 保存形式が統一される

ようになります。

## 37. 研究・開発としての実務ワークフロー

おすすめの進め方はこうです。

1. まず controller を短い `smoke test` で回す
2. `npz` を保存する
3. `xy` 図を作る
4. `u_log` と `solve_time` を見る
5. `ref_index_log` で参照進行を確認する
6. 必要なら GIF を作る
7. 比較実験は最後にまとめて回す

この順番にすると、無駄な再計算が減ります。

## 38. この repo で身につけるべき「周辺技術」

最後に整理すると、この repo で本当に身につけたいのは
制御理論だけではなく、次の周辺技術です。

- 実験結果を flat な `dict` で設計する技術
- 配列・summary・media を別フォーマットで保存する技術
- 生ログを先に保存し、後処理を分離する技術
- `matplotlib` と `imageio` で可視化パイプラインを作る技術
- CLI で再現可能な実験条件を管理する技術
- 複数 controller を dispatch table で切り替える技術
- デバッグのために必要なログを最初から設計する技術

これらは、制御系シミュレーション repo を「研究用のメモ」ではなく
「育つプロジェクト」にするための技術です。
