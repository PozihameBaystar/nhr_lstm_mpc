# AIに作らせるためのモジュール設計ガイド（nhr_lstm_mpc 編）

[CHEATSHEET.md](./CHEATSHEET.md) は「自分の手でコードを書く」ための資料です。
このガイドは **「AI にコードを書かせる前提で、人間は何を決め、何を頼み、何を確かめるか」** を学ぶための資料です。

題材は、このリポジトリ（学習ダイナミクス + MPC / MPPI によるユニサイクル追従）です。

---

## 0. このガイドの使い方

### 0.1 人間と AI の分担

| 人間がやること | AI に任せること |
|---|---|
| システムを部品に分ける | 部品の中身を書く |
| 部品同士の **契約**（入出力・shape・単位・不変条件）を決める | 契約どおりに実装する |
| どの理論式を使うかを決め、導出を確認する | 式をコードに落とす |
| **検収基準** を決め、結果を見て判断する | テスト・比較スクリプトを書いて回す |

AI はコードを書く速度では人間にまず負けません。
しかし「どう分けるか」「何が正しいか」を決めないまま頼むと、**それらしく動くが静かに間違ったコード** が出てきます。
このガイドは、その「決める側」の仕事を身につけるためのものです。

### 0.2 読み方

| 目的 | 読む場所 |
|---|---|
| 部品を揃えると何ができるか知りたい | 2章（地図）、3章（レシピ） |
| ある部品を AI に作らせたい | 4章の該当部品の「依頼テンプレ」をコピーして使う |
| AI のコードを受け取った | 4章の「検収」と 6章 |
| 頼み方を一般化したい | 5章 |
| 動かない / 結果がおかしい | 7章（このリポジトリで実際に起きた事例） |

---

## 1. 基本の考え方

### 1.1 AI に渡すべきは「やりたいこと」ではなく「契約」

「LSTM でダイナミクスを学習して MPC に組み込んで」と頼むと、AI は次のようなことを全部自分で決めてしまいます。

- 状態を `[x, y, θ]` にするか `[x, y, cosθ, sinθ]` にするか
- 配列の shape を `(T, 4)` にするか `(4, T)` にするか
- checkpoint に何を保存するか
- 予測を絶対値で出すか差分で出すか

1回の会話で全部作らせれば、一応つじつまは合います。
しかし部品を後から差し替えたり、別の会話で追加させたりすると、**つなぎ目が合わなくなります**。

そこで、人間が部品ごとに **契約** を決めて渡します。

```text
契約 = その部品が
  - 何を受け取るか（引数・shape・dtype・単位）
  - 何を返すか
  - 何を必ず守るか（不変条件。例: c² + s² = 1 を保つ）
  - 何に依存してよいか / いけないか
```

契約が決まっていれば、AI は部品単位でかなり正確に書けますし、部品を後から差し替えることもできます。

### 1.2 1回の依頼 = 1部品 + 検証方法

1回の依頼で頼むのは、1つの部品と、その部品が正しいことを確かめる方法です。
「全部作って」ではなく、「この部品を、この契約で、このテストが通るように作って」と頼みます。

検証方法を一緒に頼む理由は単純で、**AI は「動いた」と「正しい」を区別せずに報告することがある** からです。
テストの中身と出力を見せてもらえば、人間がそれを判断できます。

### 1.3 AI が得意なこと・苦手なこと

得意なこと:

- 契約が決まった部品の実装
- 定型処理（argparse、保存・読込、可視化、ログ）
- 既存コードと同じ形の部品の追加（「`HistoryMPPIController` と同じ形で GRU 版を」）
- テストや比較スクリプトを書くこと

苦手なこと（= 人間が見張る所）:

- **静かに間違う**: エラーは出ないのに値が違う（勾配、理論式の係数、符号、インデックスのずれ）
- **「動いた」を「正しい」と報告する**: `success_ratio = 1.0` でも追従していない、など
- **コピペで増殖する**: ほぼ同じ関数を 7 本並べる
- **周辺への影響を見落とす**: `.gitignore`、モジュール先頭の import の副作用、README と実装のズレ

7章の事例は、全部このリポジトリで実際に起きたものです。

---

## 2. 全体地図：部品とつながり

```text
[0] 共通仕様（状態・入力・dt・shape の約束。コードではなく文書）
 │
 ├─[1] 真のダイナミクス ─────────────────────────────┐
 │       │                                             │ plant として使う
 │       ├─[2] 入力系列ジェネレータ                     │
 │       │       └─[3] データ生成スクリプト ─→ CSV      │
 │       │                                   │          │
 │       │                    [4] Dataset ←──┘          │
 │       │                         │                    │
 │       │   [5] 学習モデル ──→ [6] 学習スクリプト ─→ checkpoint
 │       │                                       │      │
 │       │               ┌───────────────────────┤      │
 │       │               ↓                       ↓      │
 │       │        [7] Predictor          [8] 拡張状態ラッパ
 │       │         （推論 API）            （Markov 化）  │
 │       │               │                       │      │
 │       ├─[9] 厳密 acados MPC                   │      │
 │       │                       [10] learned acados MPC│
 │       │                            （L4CasADi）       │
 │       └─[11] MPPI（厳密 / 学習モデル。微分不要）       │
 │                                                      │
 ├─[12] 参照軌道（TrackBuilder → CSV → ReferenceManager）│
 │                                                      │
 └─[13] 閉ループ（plant = [1]、controller = [9][10][11]）←┘
          └─[14] 比較・可視化
```

| # | 部品 | このリポジトリでの場所 | 一言 |
|---|---|---|---|
| 0 | 共通仕様 | （このガイド 4.0） | 全部品の前提 |
| 1 | 真のダイナミクス | `dynamics/unicycle.py` | 正解の世界 |
| 2 | 入力系列ジェネレータ | `dynamics/unicycle.py` の `make_twist_balanced` | 学習データの多様性を決める |
| 3 | データ生成スクリプト | `scripts/make_and_save_data_sincos.py` | [1]と[2]を回して CSV に |
| 4 | Dataset | `data/datasets.py` | CSV を学習用の窓に切る |
| 5 | 学習モデル | `models/*.py` | ダイナミクスの近似 |
| 6 | 学習スクリプト | `scripts/train_*.py` | [4]で[5]を学習し checkpoint に |
| 7 | Predictor | `predictors/*.py` | checkpoint → NumPy 推論 API |
| 8 | 拡張状態ラッパ | `control/learned_dynamics_wrappers.py` | 履歴付きモデルを `z_next = f(z, u)` に |
| 9 | 厳密 acados MPC | `control/acados_mpc.py` | 基準となる最適化 MPC |
| 10 | learned acados MPC | `control/learned_acados_mpc.py` | [8]を L4CasADi で acados に |
| 11 | MPPI | `control/learned_mppi.py` | サンプリングで解く MPC |
| 12 | 参照軌道 | `reference/*.py` | 走らせたいコース |
| 13 | 閉ループ | `simulation/closed_loop.py` | controller と plant を回す |
| 14 | 比較・可視化 | `scripts/compare_control_sim.py` | 複数 controller の結果を並べる |

---

## 3. 組み合わせレシピ：「この部品を揃えると、これができる」

レシピごとに、揃える部品、AI に頼む順番、完成の判定を書きます。

### レシピ A：厳密モデルで MPC が追従するか確かめる（学習なし）

- **部品**: [0] → [1] → [12] → [9] → [13]
- **できること**: MPC の重み・ホライズン・参照の進め方が妥当かを、モデル誤差なしで確かめられる
- **完成の判定**: 1周の XY RMSE が数 cm 程度。入力が上下限に張り付いて往復していない
- **なぜ最初にやるか**: 後で学習モデルを入れて性能が悪かったとき、原因がモデルなのか controller なのかを切り分ける **基準線** になるから

### レシピ B：学習ダイナミクスモデルを作る

- **部品**: [0] → [1] → [2] → [3] → [4] → [5] → [6]
- **できること**: checkpoint ができる
- **完成の判定**: 検証データでの多ステップ予測誤差が小さく、学習曲線が下がっている

### レシピ C：学習モデルの開ループ精度を測る

- **部品**: レシピ B + [7] + 「rollout 評価スクリプト」（`scripts/check_*_rollout.py`）
- **できること**: 同じ入力列を真のモデルと学習モデルに入れ、予測がどれだけずれていくかを見られる
- **完成の判定**: 制御に使うホライズン（例: 20 ステップ = 1 秒）で、位置誤差が許容範囲内

### レシピ D：学習モデル + MPPI（最初に試すならこれ）

- **部品**: レシピ B + [11] + [12] + [13]
- **できること**: 学習モデルで追従制御ができる
- **なぜ簡単か**: MPPI はモデルを順方向に回すだけで、**微分を使わない**。モデルの勾配が多少おかしくても動く
- **完成の判定**: レシピ A と同程度の RMSE

### レシピ E：学習モデル + acados MPC（一番難しい）

- **部品**: レシピ B + [8] + [10] + [12] + [13]
- **できること**: 勾配ベースの最適化で、学習モデルを使った MPC ができる
- **なぜ難しいか**: モデルの **ヤコビアン** が正しくないと最適化が壊れる。しかもヤコビアンが間違っていてもエラーは出ない（7.3）
- **完成の判定**: L4CasADi のヤコビアンが torch autograd と一致し、QP エラーがなく、RMSE がレシピ D と同程度

### レシピ F：新しいモデル（例：GRU）を足す

- **部品**: [5] と [6] を新規に、[7] を新規に。使い道に応じて:
  - MPPI で使うなら [11] のサブクラスを 1 つ
  - acados で使うなら [8] のラッパを 1 つ
- **頼み方のコツ**: 「既存の `LSTMDynamicsModel` / `LSTMPredictor` / `LSTMMPPIController` と **同じ API・同じ checkpoint 形式で**」と指定する（5.2）

### レシピ G：新しい controller を足す

- **部品**: controller 本体と、[13] の `solve_fn` 契約に合わせた `run_*_sim` 関数
- **頼み方のコツ**: 閉ループ本体は書かせず、「`_run_closed_loop` に渡す `solve_fn` だけ書いて」と頼む

### レシピ H：比較実験をする

- **部品**: [14] に controller を登録するだけ
- **頼み方のコツ**: 同じ条件（初期状態、参照、seed、ステップ数）で回すことを契約に入れる

---

## 4. 部品カタログ

各部品について、次の 6 項目で書きます。

- **役割**
- **契約**: AI に渡す仕様
- **これがあるとできること**
- **依頼テンプレ**: そのままコピーして使える形
- **検収**: 受け取ったコードの確かめ方
- **AI がやりがちなミス**

依頼テンプレの `【共通仕様】` は、4.0 の文書を貼り付ける場所です。

### 4.0 [0] 共通仕様（全部の依頼の先頭に貼る文書）

コードではありませんが、**一番大事な部品** です。新しい会話を始めるたびに、最初にこれを貼ります。

```text
【共通仕様】
対象: 非ホロノミックなユニサイクル型ロボット。

状態  x = [x, y, c, s]   (c = cosθ, s = sinθ。θ を直接持たない。±π の不連続を避けるため)
入力  u = [v, ω]          (v: 並進速度 [m/s], ω: 角速度 [rad/s])
入力制約 |v| ≤ 2.0, |ω| ≤ 1.0
制御周期 dt = 0.05 [s]。入力は 1 周期の間一定 (ゼロ次ホールド)

shape の約束 (時系列は「時間が先頭」):
  状態軌道   x_traj: (T+1, 4)    入力軌道 u_traj: (T, 2)
  バッチ付き x: (B, 4), 系列 (B, T, 4)
  u_traj[t] は x_traj[t] から x_traj[t+1] への遷移に使われた入力

学習モデルの約束:
  - 次状態そのものではなく残差 Δx を予測し、x_next = x + Δx とする
  - ダイナミクスは位置不変なので、モデル入力に絶対位置 (x, y) を使わない
  - 予測後の (c, s) は単位円へ射影する
  - PyTorch で書く。forward の中で in-place のスライス代入 (x[..., i] = ...) を使わない

数値: NumPy は float64、PyTorch は float32 を基本とする。
```

**なぜ効くか**: shape や状態表現の揺れは、AI が出すバグの大きな原因です。最初に固定してしまえば、そのぶんのバグが消えます。

### 4.1 [1] 真のダイナミクス

- **役割**: 「正解の世界」。データ生成にも、閉ループの plant 更新にも使う
- **契約**: `ss_disc_sincos_nhr(x: (4,), u: (2,), dt: float, eps=1e-3) -> (4,)`。ω 一定の円弧運動の **厳密解**
- **これがあるとできること**: データ生成（レシピ B）、閉ループの plant（全レシピ）、学習モデルの誤差評価（レシピ C）

**依頼テンプレ**

```text
【共通仕様】を前提に、ユニサイクルの離散ダイナミクスを 1 関数で書いてください。

- 関数: ss_disc_sincos_nhr(x, u, dt, eps=1e-3) -> np.ndarray, shape (4,)
- dt の間 (v, ω) 一定の円弧運動の厳密解で求める (Euler 近似にしない)
- ω → 0 で 0 除算しないこと。sin z / z は np.sinc を使い、
  (1 - cos z) / z は |z| < eps でテイラー展開 z/2 - z^3/24 を使う (z = ω dt)
- (c, s) は回転行列で更新し、単位円上に保つ

テストも書いて、実行結果を見せてください:
1. ω = 0 のとき直線運動と一致する
2. ω > 0 と ω < 0 の両方で、θ 表現の厳密解と 1e-12 で一致する
3. 1000 ステップ回しても c² + s² が 1 から 1e-9 以上ずれない
```

**検収**

- テスト 2 で **ω が負のケースが入っているか** を必ず見る（7.4 の ZOH の符号バグは、これがなかったせいで見逃された）
- `ω = 1e-6` のような小さい値で NaN が出ないか

**AI がやりがちなミス**

- 条件分岐を `if omega >= eps:` と書き、`abs()` を忘れる → ω が負のときだけ精度が落ちる（7.4）
- `θ = atan2(s, c)` に戻して計算し、また cos/sin に戻す（動くが、表現を変えた意味がなくなる）

### 4.2 [2] 入力系列ジェネレータ

- **役割**: 学習データの「どんな操作をしたか」を作る。データの質はほぼここで決まる
- **契約**: `make_twist_balanced(num_steps, control_time_step, control_limit: (2,), accel_limit: (2,), ..., rng) -> (num_steps, 2)`
- **これがあるとできること**: 入力空間（境界付近を含む）を偏りなく覆うデータが作れる。学習モデルが制御中に「見たことのない入力」に出会いにくくなる

**依頼テンプレ**

```text
【共通仕様】を前提に、システム同定用の入力系列ジェネレータを書いてください。

- 関数: make_twist_balanced(num_steps, control_time_step, control_limit, accel_limit,
                            switch_prob, edge_prob, edge_level_min, filter_tau, noise_std, rng) -> (num_steps, 2)
- 目標値を確率 switch_prob で切り替え、確率 edge_prob で入力上下限の近く
  (|u| ≥ edge_level_min * limit) を選ぶ
- 一次遅れフィルタ (時定数 filter_tau) で目標へ近づけ、ノイズ noise_std を加える
- 1 ステップの変化量は accel_limit * dt 以内、値は control_limit 以内に必ず収める
- 乱数は引数の rng (np.random.Generator) だけを使う (再現性のため)

検証として、10 万ステップ生成したときの
  各入力のヒストグラム、境界付近 (|u| > 0.9 limit) の割合、|Δu| の最大値
を出力するスクリプトも書いてください。
```

**検収**

- ヒストグラムが中央に偏っていないか（ランダムウォークだけだと 0 付近に偏る）
- `|Δu|` の最大値が `accel_limit * dt` 以下か
- 同じ seed で同じ系列が出るか

**AI がやりがちなミス**

- `np.random.uniform` のようなグローバル乱数を使い、seed が効かなくなる
- clip の順番を間違えて、加速度制限を破る

### 4.3 [3] データ生成スクリプト

- **役割**: [1] と [2] を回し、遷移を CSV に保存する
- **契約**: CSV の 1 行 = `x, y, c, s, v, omega, x_next, y_next, c_next, s_next`。**1 エピソード内の行は時間順に並び、行 i の `*_next` が行 i+1 の状態と一致する**
- **これがあるとできること**: [4] が、この「連続性」を手がかりにエピソードを復元できる

**依頼テンプレ**

```text
【共通仕様】を前提に、学習データ生成スクリプトを書いてください。

- argparse で save_path, seed, num_episodes, steps_per_episode, 初期位置の範囲,
  入力制限, 加速度制限を受け取る
- 各エピソード: 初期状態をランダムに選び (θ は [-π, π] 一様)、
  make_twist_balanced で入力列を作り、ss_disc_sincos_nhr で状態を進める
- 出力 CSV のヘッダは "x, y, c, s, v, omega, x_next, y_next, c_next, s_next"
- 重要: 行をシャッフルしない。エピソード内は時間順に並べる
  (読み込み側は、行 i の *_next と行 i+1 の状態が一致するかどうかでエピソード境界を判定する)
- 最後に、サンプル数と入力の平均・標準偏差・最小・最大を表示する
```

**検収**

- 隣り合う行の連続性を数えて、エピソード境界の数が `num_episodes - 1` になっているか

**AI がやりがちなミス**

- 「学習のため」と気を利かせて行をシャッフルする → 読み込み側で軌道が復元できなくなる（契約に書いておけば防げる）

### 4.4 [4] Dataset

- **役割**: CSV を軌道に戻し、学習に使う「窓」に切り出す
- **契約**:
  - `load_sincos_trajectories(csv) -> list[(x_traj (T+1,4), u_traj (T,2))]`
  - `HistoryWindowDataset(trajs, history_steps L, rollout_steps H, stride)` は辞書 `x_hist (L,4)`, `u_hist (L-1,2)`, `u_roll (H,2)`, `x_target (H,4)` を返す
  - `LSTMWarmupDataset(trajs, warmup_steps W, rollout_steps H, stride)` は辞書 `x_warm (W,4)`, `u_warm (W,2)`, `x0 (4,)`, `u_roll (H,2)`, `x_target (H,4)` を返す
  - **時刻の対応**: `u_roll[0]` は `x_hist[-1]`（または `x0`）に加える入力で、`x_target[0]` はその結果の状態
- **これがあるとできること**: 1 ステップ予測ではなく **多ステップ rollout** で学習できる（制御で使う予測に近い）

**依頼テンプレ**

```text
【共通仕様】を前提に、PyTorch の Dataset を書いてください。

(1) load_sincos_trajectories(csv_file, atol=1e-6)
    行 i の (x_next..s_next) と行 i+1 の (x..s) が atol で一致しない所をエピソード境界とし、
    [(x_traj: (T+1,4), u_traj: (T,2)), ...] を torch.float32 で返す

(2) HistoryWindowDataset(trajectories, history_steps L, rollout_steps H, stride)
    __getitem__ は dict:
      x_hist (L,4), u_hist (L-1,2), u_roll (H,2), x_target (H,4)
    時刻の対応: x_hist[-1] が「現在」、u_roll[0] は現在に加える入力、x_target[0] はその次の状態。
    u_hist は x_hist の各遷移に使われた入力 (L-1 個)

(3) LSTMWarmupDataset(trajectories, warmup_steps W, rollout_steps H, stride)
    dict: x_warm (W,4), u_warm (W,2), x0 (4,), u_roll (H,2), x_target (H,4)

検証テストも書いてください:
- 全サンプルについて x_target[0] == ss_disc_sincos_nhr(x_hist[-1], u_roll[0], dt) (atol 1e-5)
- 窓がエピソード境界をまたがない
```

**検収**

- 時刻の対応のテストが入っているか。**ここで 1 ステップずれると、学習はそれなりに進むのに制御で使えないモデルになる**（静かに間違う典型）

**AI がやりがちなミス**

- `x_target` を `x_traj[start+L-1 : ...]` から始めて 1 ステップずれる
- エピソード境界をまたいだ窓を作る

### 4.5 [5] 学習モデル

- **役割**: ダイナミクスの近似。History MLP / LSTM / Transformer の 3 種
- **契約**（共通）:
  - 残差予測: `x_next = x + Δx`
  - 入力特徴は `(c, s)` と `u` だけ（位置不変）
  - 正規化定数は `register_buffer` で持ち、`set_normalizers(...)` で設定する（state_dict に一緒に保存されるように）
  - API:
    - History 型: `forward_one_step(x_hist (B,L,4), u_hist (B,L-1,2), u_curr (B,2)) -> (B,4)`、`rollout(x_hist, u_hist, u_roll (B,H,2)) -> (B,H,4)`
    - LSTM 型: `recurrent_step(x, u, h, c) -> (x_next, h, c)`、`warmup(x_warm, u_warm) -> (h, c)`、`rollout_from_state(x0, u_roll, h, c) -> (x_pred, h, c)`
  - バッチなし入力（先頭次元なし）にも対応する
  - **in-place のスライス代入を使わない**（L4CasADi で微分を取るため。7.3）
- **これがあるとできること**: [6] で学習でき、[7][8][11] から同じ API で呼べる

**依頼テンプレ（LSTM の例）**

```text
【共通仕様】を前提に、LSTM ダイナミクスモデルを nn.Module で書いてください。

構造:
- ゲート入力は (正規化した c, s) + (正規化した u) + h。LSTM セルは自前で書く
  (nn.Linear 1 つで 4 ゲートを出し、chunk で分ける)
- ヘッドは MLP。入力は (h_next, 正規化 c,s, 正規化 u) (スキップ接続)
- 出力は正規化された Δx。delta_std を掛けて元のスケールに戻し、x に足す
- 最後に (c, s) を単位円へ射影する。射影は torch.cat で新しいテンソルを作る形にすること
  (x_out[..., 2] = ... のような in-place 代入は禁止。L4CasADi でヤコビアンが壊れるため)

API: recurrent_step / warmup / rollout_from_state / rollout_from_warmup
     (shape は【共通仕様】の約束どおり。入力にバッチ次元がなければ出力にも付けない)
正規化: x_mean, x_std, u_mean, u_std, delta_std を register_buffer で持ち、set_normalizers で設定

テスト:
1. shape テスト (バッチあり・なし)
2. 位置不変性: x, y に定数を足しても Δx が変わらない
3. torch.func で vmap(jacrev(model)) を make_fx(functionalize(...)) でトレースしたヤコビアンが
   torch.autograd.functional.jacobian と 1e-5 で一致する
4. state_dict を保存して読み直し、出力が一致する
```

**検収**

- テスト 3 があるか。これは acados で使う予定があるなら **必須**（7.3）
- `set_normalizers` で設定した値が state_dict に入るか（buffer になっているか）

**AI がやりがちなミス**

- 正規化定数を普通の属性に持ち、checkpoint に保存されない
- `x_out = x.clone(); x_out[..., 2] = ...` と書く（PyTorch としては正しいが L4CasADi で壊れる）
- 残差のスケールに状態の std（位置なら m 単位）を使う。1 ステップの変化は 1〜2 桁小さいので、Δx の std（`delta_std`）を使う方が学習しやすい

### 4.6 [6] 学習スクリプト

- **役割**: [4] のデータで [5] を学習し、checkpoint を保存する
- **契約**:
  - train / val の分割は **軌道単位**（サンプル単位で分けると、同じ軌道の隣り合う窓が両側に入って検証が甘くなる）
  - 正規化定数は **train だけ** から計算する
  - checkpoint は `{"model_type", "model_state", "config", "best_val"}`。`config` だけでモデルを再構築できること
  - 検証パスは `torch.no_grad()`（または `set_grad_enabled(False)`）
- **これがあるとできること**: [7][8] が checkpoint だけでモデルを復元できる

**依頼テンプレ**

```text
【共通仕様】を前提に、LSTMDynamicsModel の学習スクリプトを書いてください。

- データ: load_sincos_trajectories → split_trajectories で軌道単位に train/val 分割 (seed 固定)
- 正規化定数 (x_mean, x_std, u_mean, u_std, delta_std) は train 軌道だけから計算する
- 損失: rollout_from_warmup で H ステップ予測し、
  正規化状態の MSE + 正規化 Δx の MSE + heading 損失 (1 - cos 類似度) + 単位円損失
- 最適化: Adam、勾配クリップ、CUDA があれば使う
- 検証は torch.no_grad() の中で行う
- val loss 最良のとき保存:
  {"model_type": "lstm", "model_state": ..., "config": {モデル再構築に必要な全引数 + warmup_steps, rollout_steps}, "best_val": ...}
- 各エポックで train/val loss と val の XY RMSE を表示する
```

**検収**

- `config` から `LSTMDynamicsModel(**...)` が再構築できるか
- val のサンプルが train 軌道と重なっていないか

**AI がやりがちなミス**

- 全データで正規化してから分割する（情報漏れ）
- 検証パスで勾配グラフを作ってメモリを無駄にする（このリポジトリの Transformer 学習で実際にあった）

### 4.7 [7] Predictor

- **役割**: checkpoint を読み込み、NumPy で推論できる API にする。controller からモデルの細部を隠す
- **契約**: `Predictor(checkpoint_path, device)`。`.config` を持ち、`predict_rollout(...)` は NumPy を受け取って NumPy を返す。内部では `eval()` と `no_grad`
- **これがあるとできること**: rollout 評価（レシピ C）や、閉ループでの warm-up 計算

**依頼テンプレ**

```text
LSTMDynamicsModel 用の推論ラッパ LSTMPredictor を書いてください。
- __init__(checkpoint_path, device="cpu"): checkpoint["config"] からモデルを再構築し、load_state_dict, eval()
- self.config に config を保持する
- warmup(x_warm, u_warm) -> (h, c)、predict_one_step(x, u, h, c) -> (x_next, h, c)、
  predict_rollout(x_warm, u_warm, x0, u_sequence) -> (x_pred, h, c)
- 引数は NumPy、内部で float32 テンソルにし、返り値は NumPy。全メソッド @torch.no_grad()
```

**検収**: モデルを直接呼んだ結果と一致するか

### 4.8 [8] 拡張状態ラッパ（Markov 化）

- **役割**: 履歴や隠れ状態を持つモデルを、acados が扱える `z_next = f(z, u)` の形に変える
- **契約**:
  - `nn.Module`。`forward(xu: (B, z_dim + u_dim)) -> (B, z_dim)`
  - 属性 `z_dim`, `u_dim`, `x_dim`, `current_state_start`, `current_state_end`（z のどこが「現在の物理状態」か）
  - History MLP: `z = [x_hist を平坦化 (L*4), u_hist を平坦化 ((L-1)*2)]`。1 ステップ進めると窓がシフトする
  - LSTM: `z = [x (4), h (hidden), c (hidden)]`
- **これがあるとできること**: [10] で、どんな履歴付きモデルでも同じ MPC クラスに渡せる

**依頼テンプレ**

```text
学習済み LSTMDynamicsModel を、acados 用の離散システム z_next = f(z, u) に変換する nn.Module を書いてください。
- z = [x (4), h (hidden_dim), c (hidden_dim)]
- forward(xu): xu の shape は (B, z_dim + u_dim)。z と u に分け、recurrent_step を 1 回呼び、
  [x_next, h_next, c_next] を連結して返す
- 属性: z_dim, u_dim, x_dim, current_state_start=0, current_state_end=4
- パラメータは requires_grad=False、eval()

テスト:
1. ラッパを H 回適用した x 部分の軌道が、model.rollout_from_state と一致する
2. vmap(jacrev(wrapper)) を make_fx(functionalize(...)) でトレースしたヤコビアンが
   autograd のヤコビアンと一致する
```

**検収**: テスト 1 と 2。特に 2（7.3）

### 4.9 [9] 厳密 acados MPC

- **役割**: 真のモデルを使った基準の MPC（レシピ A）
- **契約**:
  - `AcadosNHRMPC(dt, horizon, Q, R, Qf, u_min, u_max, code_export_directory, nlp_solver_type)`
  - `solve(x0 (4,), x_ref_window (H+1,4), u_ref_window (H,2))` が dict を返す: `status`, `u0`, `u_opt (H,2)`, `x_opt (H+1,4)`, `acados_status`, `solve_time`
  - コスト: NONLINEAR_LS、`y = [x, u]`、`W = blkdiag(Q, R)`、終端は `Qf`
  - warm start: 前回解を 1 ステップ左にシフトして初期値にする
- **これがあるとできること**: [13] にそのまま差せる。他の controller の比較基準になる

**依頼テンプレ**

```text
【共通仕様】を前提に、acados_template で軌道追従 MPC クラスを書いてください。
- 連続時間モデル: d/dt [x, y, c, s] = [v c, v s, -ω s, ω c]。積分は ERK
- コスト NONLINEAR_LS: stage は y = [x; u] で W = blkdiag(Q, R)、terminal は y_e = x で W_e = Qf
- 入力の上下限制約。初期状態は lbx = ubx = x0 で拘束
- solver: SQP または SQP_RTI (引数で選ぶ)、HPIPM、GAUSS_NEWTON
- solve(x0, x_ref_window (H+1,4), u_ref_window (H,2)) は dict を返す:
  status ("success" か "status_<n>"), u0, u_opt, x_opt, acados_status, solve_time (solver.solve() の時間のみ)
- 前回解があれば 1 ステップ左シフトで warm start する
- code_export_directory を引数で受け取る (生成物の置き場所)
```

**検収**: レシピ A を回し、RMSE と入力の滑らかさ（`|Δu|` の平均）を見る

### 4.10 [10] learned acados MPC（L4CasADi）

- **役割**: [8] のラッパを L4CasADi で CasADi 式にし、acados の離散ダイナミクスとして使う
- **契約**:
  - `AcadosLearnedMPC(wrapper, dt, horizon, Q, R, Qf, u_min, u_max, code_export_directory, nlp_solver_type)`
  - `integrator_type = "DISCRETE"`。コストは z のうち「現在状態」スライスだけにかける
  - **ソルバ生成前に、L4CasADi のヤコビアンを torch autograd と照合し、ずれていたら例外を出す**
  - `solve(z0, x_ref_window, u_ref_window)` の返り値は [9] と同じ
- **これがあるとできること**: レシピ E

**依頼テンプレ**

```text
学習ダイナミクスを使う acados MPC クラスを書いてください。
- 引数 wrapper は nn.Module で、forward(xu: (B, z_dim+u_dim)) -> (B, z_dim)、
  属性 z_dim, u_dim, x_dim, current_state_start, current_state_end を持つ
- l4casadi.L4CasADi(wrapper, batched=True) で CasADi 化し、disc_dyn_expr に使う (integrator_type="DISCRETE")
- コスト NONLINEAR_LS: y = [z[current_state_start:current_state_end]; u]
- 重要: ソルバ生成前に、ランダムな 2 点で ca.jacobian(x_next, [z; u]) を数値評価し、
  torch.autograd.functional.jacobian(wrapper) と比較する。
  max 誤差 > 1e-3 * max(1, max|J|) なら RuntimeError を出す
- solve の返り値は AcadosNHRMPC と同じ dict
```

**検収**

- ヤコビアン照合が入っているか
- 閉ループで、`status` が success でも **入力が上下限に張り付いて往復していないか** を見る（7.7）

**AI がやりがちなミス**

- ヤコビアン照合を入れない（照合がなかったので、7.3 はエラーを出さずに素通りしていた）
- コストを z 全体（隠れ状態を含む）にかけてしまう

### 4.11 [11] MPPI

- **役割**: サンプリングベースの MPC。モデルを順方向に回すだけで微分は使わない
- **契約**:
  - 共通基底クラスが `_optimize(rollout_fn, x_ref_window, u_ref_window, name)` を持つ
  - `rollout_fn(u_samples: (K,H,2)) -> x_pred: (K,H,4)`。モデルごとの違いはこの関数に閉じ込める
  - サンプル: `u_samples = clip(ū + ε)`、`ε ~ N(0, diag(σ²))`
  - 実効摂動: `ε_eff = u_samples - ū`（clip 後）。重み付き平均と nominal 更新に使う
  - **コスト式は人間が選んで指定する**:
    - naive: `S = 追従コスト + Σ (u - u_tgt)ᵀ R (u - u_tgt)`
    - Williams: `S = 追従コスト + λ Σ (ū - u_tgt)ᵀ Σ⁻¹ ε_eff`（cross term は 1 本だけ）
  - 重み: `w = softmax(-(S - min S) / λ)`。更新: `ū ← clip(ū + Σ w ε_eff)`。解いた後、nominal を 1 ステップ左シフト
  - 乱数は `torch.Generator`（seed 固定）
- **これがあるとできること**: どんなモデルでも、`rollout_fn` を書くだけで controller になる（レシピ D・F）

**依頼テンプレ**

```text
【共通仕様】を前提に、PyTorch で MPPI の基底クラスを書いてください。

- _optimize(rollout_fn, x_ref_window (H+1,4), u_ref_window (H,2), name) -> dict
  rollout_fn(u_samples: (K,H,2)) -> x_pred: (K,H,4)  (x_pred[:, t] は u_samples[:, t] を適用した後の状態)
- num_iterations 回:
    ε ~ N(0, diag(σ²)) を (K,H,2) で生成 (torch.Generator で seed 固定)
    u_samples = clip(ū + ε)、ε_eff = u_samples - ū
    追従コスト = Σ_t (x_pred - x_ref[1:])ᵀ Q (…) + 終端 Qf
    mode == "naive":    S = 追従コスト + Σ_t (u_samples - u_ref)ᵀ R (u_samples - u_ref)
    mode == "williams": S = 追従コスト + λ Σ_t (ū - u_ref)ᵀ Σ⁻¹ ε_eff
                        (½ ūᵀΣ⁻¹ū は定数なので入れない。ε の 2 次項も入れない)
    非有限のコストは 1e12 に置き換える
    w = softmax(-(S - min S) / λ)、ū ← clip(ū + Σ_k w_k ε_eff_k)
- 最後に ū で rollout して x_opt を作り、ū を 1 ステップ左シフトして次回の初期値にする
- 返り値 dict: status, u0, u_opt, x_opt, solve_time, name

Williams モードのコスト式について、尤度比 p(ū+ε)/q(ū+ε) からの導出をコメントに書き、
「cross term が 1 回しか入っていないこと」を展開して確認した結果も説明してください。
```

**検収**

- Williams モードで、コスト式を **自分で展開して** cross term が二重になっていないか確かめる（7.2）
- 厳密モデル版で 1 周回し、平均速度が参照速度に届いているか見る

**AI がやりがちなミス**

- 「理論どおり」と言いながら、`½ vᵀ R v` と cross term を両方足す（展開すると cross term が 2 倍になる）
- 入力目標 `u_ref_window` を受け取るのに使わない
- clip 前のノイズで nominal を更新し、実際に評価した入力とずれる

### 4.12 [12] 参照軌道

- **役割**: 走らせたいコースを作り（TrackBuilder）、ステップごとの参照窓を返す（ReferenceManager）
- **契約**:
  - `TrackBuilder().add_straight(L).add_curve(radius, angle_deg, turn_left).add_clothoid(...)` のメソッドチェーン。`get_numeric_arrays_sincos(ds)` で等間隔の点列を返す
  - CSV: `x, y, c, s`（点間隔 `ds`。参照速度は `ds / dt` になる）
  - `ReferenceManager(csv, dt, num_laps)`: `get_window(i, H) -> (x_ref (H+1,4), u_ref (H,2))`、`get_state(i)`、`len()`。参照入力 `u_ref` は点列から推定する
- **これがあるとできること**: [13] がステップ i の参照を取れる。周回にも対応できる

**依頼テンプレ**

```text
参照軌道の管理クラス ReferenceManager を書いてください。
- CSV (列 x, y, c, s) を読み、参照状態 X_ref (N,4) を持つ
- 参照入力 U_ref (N,2) を点列から推定:
  v = (Δ位置 · 進行方向) / dt、ω = wrap(Δθ) / dt (Δθ は atan2 で求める)
- num_laps 周分を index % N で周回し、全周回を超えたら最終点で止める
- get_window(index, horizon) -> (x_window (H+1,4), u_window (H,2))
- get_forward_window_nearest_index(prev_index, state, search_window):
  prev_index より先の search_window 点の中で、位置が最も近い点の index を返す
```

### 4.13 [13] 閉ループ

- **役割**: controller と plant（真のダイナミクス）を交互に回し、ログと集計を返す
- **契約**:
  - 共通ループ `_run_closed_loop(name, ref_manager, solve_fn, ...)` は 1 つだけ
  - `solve_fn(x_log, u_log, x_ref_window, u_cost_window) -> sol`。sol は少なくとも `u0`, `status`, `solve_time` を持つ
  - plant 更新は **必ず** `ss_disc_sincos_nhr`（学習モデルで plant を更新しない）
  - 結果 dict: `name, x_log, x_ref_log, ref_index_log, u_log, err_log, status_log, solve_times, rmse_xy, success_ratio, mean_solve_time`
- **これがあるとできること**: 新しい controller は `solve_fn` を書くだけで回せる（レシピ G）

**依頼テンプレ（controller を追加するとき）**

```text
simulation/closed_loop.py に run_<名前>_sim を追加してください。
- 閉ループ本体は書かず、既存の _run_closed_loop を使うこと
- controller の生成と solve_fn(x_log, u_log, x_ref_window, u_cost_window) だけを書く
  (x_log[-1] が現在状態。履歴が必要なら extract_history_sequences などの既存関数を使う)
- 引数は既存の run_*_sim と同じ並び・同じ既定値にする
- acados 系なら acados 関連の import は関数の中で行う (MPPI だけの環境でも import できるように)
```

**検収**: 既存の `run_*_sim` と diff を取り、違いが controller 部分だけになっているか

**AI がやりがちなミス**

- 既存の閉ループをコピペして新しいループを作る（このリポジトリでは 7 本まで増えた。7.6）

### 4.14 [14] 比較・可視化

- **役割**: 複数 controller を同条件で回し、summary JSON・図・GIF を出す
- **契約**: `controller_map = {名前: (run 関数, 固有の引数)}`。共通の引数（参照、dt、重み、ステップ数など）は 1 か所で組み立てる
- **依頼テンプレ**: 「`controller_map` に `<名前>` を登録してください。共通引数 `common_kwargs` はそのまま使い、固有の引数だけ追加してください」

---

## 5. 頼み方の型

### 5.1 新しい部品を作らせる

```text
【共通仕様】
【この部品の契約】(4章のテンプレ)
【使ってよい既存部品】ファイル名と関数名
【使ってはいけないもの / 変えてはいけないもの】
【テスト】何をどの許容誤差で確かめるか。実行して結果を見せること
```

「変えてはいけないもの」を書くのがコツです。書かないと、AI は既存コードを「ついでに」直します。

### 5.2 既存と同じ形で追加させる

```text
既存の <LSTMMPPIController> と同じ API・同じ引数の並び・同じ返り値で、<GRU> 版を作ってください。
まず既存コードを読んで、契約 (引数・返り値・shape) を箇条書きで説明してから実装してください。
```

「契約を先に説明させる」と、AI が既存コードをどう理解したかを実装前に確かめられます。理解が間違っていたら、その時点で止めます。

### 5.3 理論式を実装させる

```text
<Williams 型 MPPI のサンプルコスト> を実装してください。
1. 先に導出を書いてください (どの分布の尤度比から、どの項が出てくるか)
2. 実装した式を展開し、各項が導出のどの項に対応するかを表にしてください
3. サンプル間で定数になる項はどれか、入れたか入れていないかを明記してください
```

**式の正しさは AI の自己申告で判断しない** のが原則です。展開表を自分で見て判断します（7.2）。

### 5.4 リファクタさせる

```text
<closed_loop.py の重複ループ> を共通化してください。挙動は一切変えないこと。
検証:
1. 変更前のコードをコピーして残し、変更前後で同じコマンド (seed 固定) を実行する
2. 出力 npz の全配列を比較し、最大差分を表で見せる (ビット一致を期待)
```

「挙動を変えない」と言葉で頼むだけでは足りません。**変更前後の出力の数値比較** を条件にします。

### 5.5 デバッグさせる

```text
<lstm_acados で QP エラー (ACADOS_MINSTEP) が出る>。いきなり直さないでください。
1. まず、どのステップから何が起きているかをログから表にしてください
2. 原因の仮説を 3 つ以上挙げ、それぞれを切り分ける実験を提案してください
3. 実験を実行し、どの仮説が支持されたかを数値で示してください
4. 根本原因を特定してから修正してください。修正後は同じ実験で改善を示してください
```

「いきなり直さない」が重要です。AI は症状を消す修正（例: QP の反復回数を増やす）に飛びつきがちです。

### 5.6 ドキュメントを追従させる

```text
今回の変更で README / CHEATSHEET の記述と実装がずれた箇所を探し、一覧にしてから直してください。
```

---

## 6. 検収ツールキット

AI のコードを受け取ったときに使う確認方法です。どれも「AI にこのチェックを書かせて、結果を見せてもらう」形で使えます。

| # | チェック | 何がわかるか | 例 |
|---|---|---|---|
| 6.1 | shape の assert | つなぎ目の不一致 | `assert x_pred.shape == (K, H, 4)` |
| 6.2 | 真のモデルとの 1 ステップ一致 | Dataset の時刻ずれ、ダイナミクスの誤り | `x_target[0] == f(x_hist[-1], u_roll[0])` |
| 6.3 | 変更前後の出力の数値比較 | リファクタで挙動が変わっていないか | npz の全配列の最大差分が 0 |
| 6.4 | ヤコビアン照合 | 微分経路（L4CasADi など）の誤り | `max|J_l4c - J_autograd| < 1e-5` |
| 6.5 | コストの切り分け | ソルバの失敗か、モデルの悪用か | 下記 |
| 6.6 | 依存を切って実行 | 不要な依存が入っていないか | `sys.meta_path` で acados の import を失敗させて MPPI を回す |
| 6.7 | 入力の振る舞いを見る | 「success」なのに壊れている | `|Δu|` の平均、上下限への張り付き率 |
| 6.8 | 理論値との比較 | 式の係数・符号の誤り | 平均速度が参照速度 0.2 m/s に届くか |

### 6.5 コストの切り分け（ソルバの失敗か、モデルの悪用か）

最適化型 MPC の解 `u_opt` がおかしいときは、次の 3 つを比べます。

```text
J_model(u_opt) : 学習モデルで u_opt を rollout したときのコスト
J_model(u_ref) : 学習モデルで参照入力を rollout したときのコスト
J_true(u_opt)  : 真のモデルで u_opt を rollout したときのコスト
```

| 観察 | 解釈 |
|---|---|
| `J_model(u_opt) > J_model(u_ref)` | ソルバが自分のモデル上ですら最適化できていない → 勾配やソルバ設定を疑う |
| `J_model(u_opt) < J_model(u_ref)` なのに `J_true(u_opt)` が大きい | 最適化が学習モデルの「穴」を突いている（モデルの悪用） → データの範囲やモデルを疑う |
| どちらも小さい | controller は正常。追従が悪いなら参照の進め方や重みを疑う |

7.3 の調査はこの表で一発で方向が決まりました（1 行目のパターン）。

---

## 7. このリポジトリで実際に起きた事例

全部、エラーは出ずに「それらしく動いていた」ものです。

### 7.1 `.gitignore` の `data/` がパッケージを飲み込んだ

- **症状**: `nhr_lstm_mpc/data/datasets.py` が git に入っていなかった。clone し直すと学習スクリプトが ImportError になる
- **なぜ気づきにくいか**: 手元にはファイルがあるので、手元では何も起きない
- **防ぐ一文**: 「`.gitignore` を編集したら、`git check-ignore -v` で、無視したくないファイルが無視されていないか確認して」
- **見つけ方**: `git ls-files` で、パッケージの全モジュールが追跡されているか見る
- **修正**: `/data/`（先頭に `/` を付け、ルート直下だけにする）

### 7.2 Williams MPPI のコストで cross term が二重になっていた

- **症状**: Williams モードの追従が悪い（厳密モデルでも 1 周 RMSE 0.35 m）
- **原因**: `½ vᵀ R v`（v = ū + ε）と cross term `ūᵀ R ε` を **両方** 足していた。前者を展開すると、すでに `ūᵀ R ε` が入っている
- **なぜ気づきにくいか**: どちらの項も論文に出てくるので、コードを読むと「理論どおり」に見える
- **防ぐ一文**: 5.3 の「展開して、各項を導出に対応させた表を出して」
- **見つけ方**: 6.8。平均速度が 0.071 m/s しか出ておらず、参照の 0.2 m/s に届いていなかった
- **修正後**: cross term 1 本だけにし、受動分布の中心を参照入力にすると、RMSE 0.028 m

### 7.3 in-place 代入で L4CasADi のヤコビアンだけが壊れていた

- **症状**: LSTM + acados MPC で、QP エラー（`ACADOS_MINSTEP`）が出て追従が破綻。QP エラーより前から、入力が ±上限を往復していた
- **原因**: `_project_orientation` の `x_out[..., 2] = c / norm`。L4CasADi はヤコビアンを `make_fx(functionalize(vmap(jacrev(model))))` で作るが、この in-place 代入があると **forward 値は正しいままヤコビアンだけが壊れる**。具体的には、x 位置の行に sinθ の行の微分がそのまま入っており（c, s の行も壊れていた）、acados からは「v を出しても x は動かず、ω を回すと x が進む」モデルに見えていた
- **なぜ気づきにくいか**:
  - forward は正しいので、学習も MPPI も正常に動く
  - PyTorch のコードとしても正しい
  - 1 ステップ目は `status = success` を返す
- **防ぐ一文**: 共通仕様に「forward で in-place のスライス代入を使わない」と書き、モデル依頼時に「make_fx(functionalize(...)) を通したヤコビアンの照合テスト」を必須にする
- **見つけ方**: 6.5 のコストの切り分け（`J_model(u_opt)` が `J_model(u_ref)` の 10〜100 倍）→ 6.4 のヤコビアン照合（誤差 1.0）→ 変換を 1 段ずつ外して、PyTorch の `functionalize` の段階で壊れることを特定（`jacrev`、`vmap`、`make_fx` 単体では正しかった）
- **修正**: `torch.cat` による out-of-place 実装。再発防止として、`AcadosLearnedMPC` の生成時にヤコビアン照合を入れた
- **修正後**: 1周の RMSE 0.0199 m、success 1.000、QP エラー 0件。厳密モデルの acados（0.0176 m）とほぼ同等になった。修正前は 40 ステップで RMSE 0.53 m、success 0.375。forward の値は変わらないので、LSTM + MPPI の結果は修正前とビット単位で一致した

### 7.4 ZOH 離散化で ω が負のときだけ近似式に落ちていた

- **症状**: なし（使われていなかったので、たまたま表に出なかった）
- **原因**: `if omega >= 1e-2:`。`abs()` がないので、ω が負だと常に Euler 近似の分岐に入る
- **防ぐ一文**: 「テストは符号の両側（正と負）を必ず含めて」
- **見つけ方**: 4.1 のテスト 2

### 7.5 README に「acados なしで MPPI が動く」とあるのに、動かなかった

- **原因**: `closed_loop.py` が、モジュール先頭で acados / L4CasADi を import していた
- **防ぐ一文**: 「オプション依存は、それを使う関数の中で import して」
- **見つけ方**: 6.6（依存を切って実行）

### 7.6 ほぼ同じ閉ループが 7 本に増えた

- **原因**: controller を追加するたびに、AI が既存の関数をコピペした
- **何が困るか**: 1 か所直すと残り 6 か所も直す必要がある（MPPI に `use_reference_input` を通すだけで 4 か所の修正が要った）
- **防ぐ一文**: 4.13 の「閉ループ本体は書かず `_run_closed_loop` を使うこと」
- **修正時の検収**: 6.3。全 7 controller で変更前後の出力がビット一致することを確認した

### 7.7 `success_ratio = 1.0` でも制御は壊れていた

- **症状**: 7.3 の LSTM acados は、最初の 13 ステップが全部 `success` だった。しかし入力は ±上限の往復
- **教訓**: ソルバの `status` は「ソルバが計算を終えた」ことしか示さない。**制御として妥当か** は、入力の振る舞い（6.7）と追従誤差を見て人間が判断する

---

## 8. 作る順番と、最初の一言

### 8.1 依存関係に沿った順番

```text
[0] 共通仕様
 → [1] ダイナミクス → [12] 参照 → [9] 厳密 MPC → [13] 閉ループ   …… レシピ A で基準線を作る
 → [2] 入力ジェネレータ → [3] データ生成 → [4] Dataset
 → [5] モデル → [6] 学習 → [7] Predictor                          …… レシピ B, C
 → [11] MPPI                                                        …… レシピ D (微分不要で先に動かす)
 → [8] ラッパ → [10] learned acados                                 …… レシピ E (最後に)
 → [14] 比較
```

**簡単で確実なものから作り、各段階で基準線を持つ** のがポイントです。
レシピ A の基準線があれば「学習モデルが悪いのか controller が悪いのか」を切り分けられますし、レシピ D の結果があれば「acados 側の問題か」を切り分けられます。

### 8.2 プロジェクトの最初に AI に渡す一言（テンプレ）

```text
これから、学習ダイナミクスを使った MPC の実験リポジトリを部品ごとに作ります。
今回の会話では部品 [<番号>] だけを作ります。他の部品には触れないでください。

【共通仕様】
(4.0 を貼る)

【既存部品】
(既にある部品のファイル名と契約を箇条書きで)

【今回の部品の契約】
(4章のテンプレを貼る)

【完了条件】
- テストを書いて実行し、出力をそのまま見せる
- 契約からはみ出した変更 (他ファイルの修正、引数の追加など) をした場合は、その一覧を最後に出す
```

---

## 付録：このガイドと他の資料の関係

| 資料 | 目的 | いつ読むか |
|---|---|---|
| [README.md](./README.md) | 何ができるか、どう実行するか | 最初 |
| **AI_MODULE_GUIDE.md**（これ） | 何を AI に作らせ、どう頼み、どう確かめるか | AI に依頼する前と、受け取った後 |
| [CHEATSHEET.md](./CHEATSHEET.md) | 数学と実装の中身 | AI の出したコードの中身を理解したいとき、理論式を確かめるとき |
| [CODING_VOCAB.md](./CODING_VOCAB.md) | 用語集 | AI の説明に知らない語が出てきたとき |
