# CODING_VOCAB for `nhr_lstm_mpc`

このファイルは、このリポジトリを読む・直す・拡張するための
「制御工学 + 機械学習 + 実装」の語彙辞典です。

使い方は 2 通りです。

1. コードを読んでいて意味が曖昧な単語を引く
2. 自分で似た repo を書くときに、必要な概念が抜けていないか確認する

`CHEATSHEET.md` が「流れの地図」なら、
こちらは「言葉の辞書」です。

## 1. この repo を読むときの前提

この repo の本質は、

- ユニサイクル型ロボット
- `cos(theta), sin(theta)` 状態
- 系列モデルによる learned dynamics
- acados MPC と MPPI による追従制御

です。

したがって、語彙も次の 5 層に分けると理解しやすいです。

1. ダイナミクスと幾何
2. データと学習
3. MPC / acados
4. MPPI
5. Python / PyTorch 実装

## 2. ダイナミクスと幾何の語彙

| 用語 | この repo での意味 | 重要ポイント |
| --- | --- | --- |
| nonholonomic | 非ホロノミック拘束を持つロボット | 横方向へ瞬時に自由移動できない。ユニサイクルはその代表例 |
| unicycle model | ユニサイクル型移動体の運動モデル | `v` と `omega` で状態が進む最小モデル |
| state | 状態ベクトル | 主に `x = [x, y, c, s]` |
| input / control | 制御入力 | `u = [v, omega]` |
| heading | 機体の向き | この repo では `theta` ではなく `c = cos(theta), s = sin(theta)` を主に使う |
| orientation embedding | 姿勢を `cos, sin` で埋め込むこと | 角度ラップ問題を避けるための定番手法 |
| trajectory | 時系列の状態と入力列 | `x_traj: (T+1,4)`, `u_traj: (T,2)` |
| rollout | モデルを複数ステップ連続適用すること | 学習でも制御でも最重要 |
| continuous-time dynamics | 連続時間微分方程式 | `dot(x)=f(x,u)` |
| discrete-time dynamics | 離散時間状態遷移 | `x_{k+1}=f_d(x_k,u_k)` |
| Euler integration | オイラー法 | 実装が簡単だが精度は低い |
| RK4 | Runge-Kutta 4 次法 | 1 step の積分精度が高い |
| ZOH | Zero-Order Hold | 区間内で入力一定と仮定した離散化 |
| sinc / cosc | `sin(z)/z`, `(1-cos z)/z` 型の関数 | 小 `omega` でも安定した `cos-sin` 離散化に便利 |
| curvature / kappa | 曲率 | 参照軌道生成では `kappa = 1/radius` のように使う |
| arc | 円弧セグメント | 一定曲率区間 |
| clothoid | クロソイド | 曲率が線形に変化する緩和曲線 |
| track builder | 軌道セグメントをつなぐビルダ | [track_builder.py](./track_builder.py) |
| reference trajectory | 追従したい目標軌道 | `track_data.csv` から読み込む |
| reference input | 参照軌道から逆算・推定した入力列 | `ReferenceManager._estimate_inputs()` が計算 |
| position invariance | 絶対位置に依存しない性質 | ユニサイクルの理想ダイナミクスは `x,y` ではなく向きと入力に依存する |
| circle constraint | `c^2+s^2=1` | 数値誤差や学習誤差で単位円から外れるのを防ぐ |

## 3. `theta` と `cos-sin` の語彙

| 用語 | この repo での意味 | 重要ポイント |
| --- | --- | --- |
| angle wrapping | 角度を `[-pi, pi)` に折り返す処理 | `theta` 直接表現では必須 |
| wrap angle | 角度差を最短角で表現すること | notebook では `wrap_angle` を使う |
| `c,s` error | `cos(theta), sin(theta)` の誤差 | 小角では `theta` 誤差二乗に近いが完全一致ではない |
| heading dot product | `c c_ref + s s_ref` | LSTM の heading loss に使う |
| orientation projection | `c,s` を単位円へ戻す処理 | LSTM recurrent step の後で正規化している |
| small-angle approximation | 小角近似 | `2 - 2 cos(e_theta) ≈ e_theta^2` |
| representation mismatch | 理論では `theta`、実装では `c,s` を使う差 | これが理論と実装のズレの代表例 |

## 4. データ生成と識別の語彙

| 用語 | この repo での意味 | 重要ポイント |
| --- | --- | --- |
| identification dataset | システム同定用データ | 真のダイナミクスから作る教師データ |
| excitation | 系に与える入力の多様性 | 学習モデルの汎化性能を左右する |
| balanced twist | バランスよく作られた入力列 | `make_twist_balanced()` は境界・内部・平滑性を両立させる |
| switch probability | 入力目標を切り替える確率 | 入力系列の変化頻度を決める |
| edge probability | 入力境界付近を狙う確率 | 飽和近傍のデータを増やす |
| filter tau | 入力列平滑化の時定数 | 急峻すぎる入力を減らす |
| episode | 1 本の連続軌道サンプル | CSV は多 episode を縦に連結した形 |
| continuity check | 隣接行が同じ軌道か判定する処理 | `x_next[i] == x_curr[i+1]` を使って trajectory 復元する |
| trajectory split | 連結 CSV を各軌道へ戻す処理 | [nhr_dataset.py](./nhr_dataset.py) の `load_sincos_trajectories()` |
| train/val split | 軌道単位で学習・検証に分割 | サンプル単位でなく trajectory 単位に分けることが重要 |
| stride | 窓の切り出し間隔 | データ数と相関を調整するノブ |
| warmup window | LSTM hidden state 初期化用の実測系列 | `x_warm`, `u_warm` |
| history window | 有限履歴 MLP 用の過去窓 | `x_hist`, `u_hist` |
| rollout target | 多ステップ先の教師軌道 | `x_target` |

## 5. 学習モデルの語彙

| 用語 | この repo での意味 | 重要ポイント |
| --- | --- | --- |
| learned dynamics | 学習で得た状態遷移モデル | 真の `f_d` の近似器 |
| residual prediction | `x_next` ではなく `delta_x` を予測 | 1 step 変化量を学ぶ方が安定しやすい |
| History MLP | 有限履歴ベースの MLP | 過去 `L` ステップを明示的特徴量として入力 |
| LSTM dynamics model | hidden state を持つ系列モデル | warm-up で `h,c` を初期化して rollout する |
| gate input | LSTM のゲートに入れる入力 | この repo では `(c,s,u,h)` を使う |
| skip connection | hidden state 以外の特徴を head に直接入れること | `h` に全部押し込まず `(c,s,u)` を直接使う |
| hidden state | LSTM の内部記憶 | `h`, `c` |
| warmup | 実測系列で hidden state を温める工程 | 推論時にも制御時にも重要 |
| predictor | checkpoint を読み込み推論 API を提供するラッパ | `HistoryPredictor`, `LSTMPredictor` |
| wrapper | 学習モデルを controller が扱いやすい形に包むもの | `HistoryAugmentedDynamics`, `LSTMAugmentedDynamics` |
| checkpoint | 学習済み重みと設定値の保存ファイル | `.pth` |
| config | checkpoint に一緒に保存するモデル設定 | `history_steps`, `hidden_dim`, `warmup_steps` など |
| normalizer | 平均・標準偏差による正規化器 | `x_mean`, `x_std`, `u_mean`, `u_std` |
| delta_std | 状態変化量の標準偏差 | LSTM の `delta loss` 用。`x_std` と別物 |
| state loss | 状態 rollout 誤差 | 正規化状態に対する MSE |
| delta loss | 状態変化量の誤差 | 長期 rollout のドリフト抑制に効く |
| heading loss | 向き誤差を内積で測る損失 | `1 - dot([c,s],[c_ref,s_ref])` |
| circle loss | 単位円拘束の損失 | `c^2+s^2-1` を罰する |
| grad clip | 勾配 clipping | LSTM 学習で勾配爆発を防ぐ |
| generalization | 学習範囲外でも動く性質 | 位置不変性と励振設計が効く |

## 6. loss と評価の語彙

| 用語 | この repo での意味 | 重要ポイント |
| --- | --- | --- |
| state MSE | 正規化状態誤差の MSE | 学習の基本損失 |
| rollout loss | 1 step ではなく連続 rollout 全体に対する損失 | controller での使い方に近い |
| open-loop evaluation | 予測だけ回して誤差を見る評価 | controller の影響を除いてモデル自体を見る |
| closed-loop evaluation | controller を通して追従性能を見る評価 | 最終的に最も重要 |
| xy RMSE | 平面位置誤差の RMSE | この repo の基本指標 |
| success ratio | `status == success` の割合 | solver の安定性指標 |
| solve time | 1 ステップあたりの計算時間 | リアルタイム性の指標 |
| nonfinite rollout | `nan` や `inf` を含む rollout | learned model / controller の破綻サイン |

## 7. MPC と最適制御の語彙

| 用語 | この repo での意味 | 重要ポイント |
| --- | --- | --- |
| MPC | Model Predictive Control | 予測モデル上で有限 horizon 最適化し、先頭入力だけ適用する |
| OCP | Optimal Control Problem | horizon 上の状態・入力列最適化問題 |
| horizon | 予測長 | 長いと先読みできるが計算量とモデル誤差蓄積が増える |
| stage cost | 各時刻で足し込むコスト | `Q`, `R` に対応 |
| terminal cost | 終端時刻のコスト | `Qf` に対応 |
| tracking cost | 参照からのずれを罰するコスト | 状態追従が主役 |
| input cost | 入力の大きさや参照入力偏差を罰するコスト | 実務上の滑らかさや穏当さに効く |
| hard constraint | 必ず守る制約 | `u_min`, `u_max` など |
| warm start | 前回解を初期値にすること | NMPC の定番 |
| receding horizon | 1 ステップ実行して horizon を前へずらす枠組み | MPC と MPPI の共通原理 |
| baseline controller | 厳密モデルで作った比較基準 controller | この repo では `AcadosNHRMPC` |
| learned controller | 学習モデルを内部 rollout に使う controller | acados 版と MPPI 版がある |

## 8. acados の語彙

| 用語 | この repo での意味 | 重要ポイント |
| --- | --- | --- |
| acados | 高速 OCP solver ライブラリ | NMPC 実装の核 |
| CasADi | 数式グラフと自動微分のライブラリ | acados モデル定義に使う |
| `AcadosModel` | モデル定義オブジェクト | 状態・入力・ダイナミクス・cost 出力を入れる |
| `AcadosOcp` | OCP 全体の設定 | cost, constraints, solver options を持つ |
| `AcadosOcpSolver` | 実際に解く solver | `solve()`, `set()`, `get()` を使う |
| `NONLINEAR_LS` | 非線形最小二乗型 cost | `y` と `yref` のずれを `W` で評価する |
| `cost_y_expr` | stage cost で見たい出力ベクトル | この repo では通常 `[x, u]` |
| `cost_y_expr_e` | terminal cost で見たい出力ベクトル | 通常は `x` のみ |
| `yref` | stage 参照 | 各 stage の `[x_ref, u_ref]` |
| `W`, `W_e` | stage / terminal の重み行列 | `Q`, `R`, `Qf` を組み込む |
| `lbu`, `ubu`, `idxbu` | 入力上下限制約 | hard bounds を設定する |
| `x0` binding | 初期状態固定 | 先頭 stage の `lbx`, `ubx` を同じ値にする |
| `ERK` | 明示 Runge-Kutta 積分 | 厳密モデル acados 版で使用 |
| `DISCRETE` | 離散写像モデル | learned dynamics acados 版で使用 |
| `GAUSS_NEWTON` | least-squares 近似用ヘッセ近似 | 非線形 least squares と相性が良い |
| `HPIPM` | acados の QP solver | `PARTIAL_CONDENSING_HPIPM` を使用 |
| partial condensing | OCP を部分凝縮して QP を解く手法 | 大規模問題の速度と安定性のバランス |
| Levenberg-Marquardt regularization | ヤコビアン悪条件を和らげる正則化 | learned model 版で特に重要 |
| SQP | Sequential Quadratic Programming | 通常の反復型 NMPC |
| SQP_RTI | Real-Time Iteration | 1 反復で高速だが精度は落ちやすい |
| `l4casadi` | PyTorch モデルを CasADi 経由で acados に渡す橋渡し | learned acados MPC の要 |

## 9. MPPI の語彙

| 用語 | この repo での意味 | 重要ポイント |
| --- | --- | --- |
| MPPI | Model Predictive Path Integral control | サンプルベースの確率的最適化 |
| nominal | 現在の最良入力列の推定 | `u_nominal` |
| sample / rollout sample | nominal にノイズを加えて作る候補入力列 | 各サンプルをモデルで rollout する |
| perturbation / epsilon | nominal に足す摂動ノイズ | `U = U_nominal + epsilon` |
| proposal distribution | サンプルを発生させる分布 | 普通は Gaussian |
| temperature / lambda | サンプル重みの鋭さを決めるパラメータ | 小さいと最良サンプルに寄る |
| beta / rho | コスト最小値による数値安定化項 | `exp(-(J-beta)/lambda)` の `beta` |
| importance weight | サンプル重み | softmax 的に計算される |
| weighted update | 重み付きノイズ平均で nominal を更新 | MPPI の核心 |
| naive MPPI | 実装寄りの簡素な MPPI | この repo では `gamma=0` |
| theory MPPI / Williams MPPI | 交差項を含む path integral 系の MPPI | この repo では `gamma=1` |
| cross term | `u^T Sigma^{-1} epsilon` | theory MPPI の追加項 |
| state-only cost | 入力二次項を持たない状態コスト | theory MPPI で使う |
| input effort cost | `u^T R u` などの入力大きさペナルティ | naive MPPI で使う |
| control clipping | サンプル入力を上下限で切ること | 理論分布を歪めるので注意 |
| finite-sample effect | サンプル数有限による近似誤差 | 理論と実装の差の代表 |
| `gamma` | MPPI mode 選択子 | `0.0=naive`, `1.0=theory` |
| `noise_sigma` | サンプルノイズの標準偏差 | 探索の広さを決める |
| `num_samples` | サンプル数 | 精度と計算量のトレードオフ |
| `num_iterations` | 1 制御ステップ内の MPPI 反復回数 | 多いほど nominal が詰まる |
| receding shift | 更新後 nominal を 1 ステップ左シフトして次回に使うこと | warm start の本質 |

## 10. 参照進行の語彙

| 用語 | この repo での意味 | 重要ポイント |
| --- | --- | --- |
| time scroll | 時刻に応じて参照を機械的に進めるモード | ロボットが遅れても参照は待たない |
| nearest waypoint | 前方局所窓の中で最も近い点を使うモード | 自己交差や戻りを防ぐ前進制約付き |
| search window | waypoint 探索窓 | 計算量と頑健性の調整ノブ |
| ref index | 今見ている参照点の index | `ref_index_log` に保存される |
| `x_ref_window` | horizon 分の参照状態列 | shape `(H+1, nx)` |
| `u_ref_window` | horizon 分の参照入力列 | shape `(H, nu)` |
| reference stalling | 参照 index が進まず止まる現象 | controller が止まったように見える典型原因 |

## 11. augmented state の語彙

| 用語 | この repo での意味 | 重要ポイント |
| --- | --- | --- |
| augmented state | 現在状態に履歴や hidden state を含めた拡張状態 | learned MPC で必要 |
| `z_t` | controller が持つ拡張状態 | model によって中身が違う |
| history augmented state | 過去状態列と入力列を連結したもの | History MLP 用 |
| LSTM augmented state | `x_t, h_t, c_t` を連結したもの | LSTM 用 |
| split / join augmented state | `z` を意味あるブロックへ分解・再結合する操作 | wrapper 実装で重要 |
| current state slice | `z` の中で現在状態 `x_t` が入っている範囲 | cost 設定に必要 |

## 12. Python / NumPy / PyTorch 実装語彙

| 用語 | この repo での意味 | 重要ポイント |
| --- | --- | --- |
| `np.asarray` | 既存配列を壊さず NumPy 配列化 | controller 入出力の受け口で多用 |
| `torch.as_tensor` | できるだけコピーせず tensor 化 | predictor / controller で多用 |
| `reshape` | shape を整える | history window, augmented state で頻出 |
| `np.vstack` | 行方向結合 | trajectory や `u_opt`, `x_opt` のログ化に使う |
| `torch.cat` | tensor 結合 | warmup 更新や augmented state 更新に必須 |
| broadcast | 自動拡張計算 | `u_min_t`, `u_max_t` を `(1,1,nu)` にして使う理由 |
| batch dimension | バッチ軸 | 学習だけでなく MPPI の sample 軸も batch 的に扱う |
| `register_buffer` | 学習しないがモデルと一緒に保存・device 移動したい値 | `x_mean`, `x_std`, `delta_std` など |
| `model.eval()` | 推論モードへ切り替える | dropout や batchnorm があるモデルでは必須 |
| `torch.no_grad()` | 勾配追跡を止める | predictor や controller rollout で重要 |
| `map_location` | checkpoint の device 読み替え | CPU/GPU 環境差を吸収する |
| `to(device)` | tensor / model を CPU/GPU に移す | 学習と MPPI で重要 |
| `Generator` | 再現可能な乱数生成器 | MPPI サンプル再現に便利 |
| seed fixing | 乱数種固定 | 比較実験の最低条件 |
| log accumulation | list に貯めて最後に `np.asarray` するパターン | シミュレーション実装の定番 |
| `np.savez` | 複数配列をまとめて保存 | `simulation_logs/*.npz` の主役 |
| `json.dump` | サマリ辞書の保存 | 比較結果の軽量保存 |
| `argparse` | CLI 引数定義 | 実験パラメータの管理に必須 |

## 13. コードを読む順番の語彙

| 順番 | まず見るファイル | 何を理解するためか |
| --- | --- | --- |
| 1 | [nhr_function.py](./nhr_function.py) | 真のダイナミクス |
| 2 | [make_and_save_data_sincos.py](./make_and_save_data_sincos.py) | 学習データの作り方 |
| 3 | [nhr_dataset.py](./nhr_dataset.py) | 系列窓の切り方 |
| 4 | [history_mlp_model.py](./history_mlp_model.py), [lstm_model.py](./lstm_model.py) | learned dynamics 本体 |
| 5 | [train_history_mlp.py](./train_history_mlp.py), [train_lstm.py](./train_lstm.py) | loss と学習フロー |
| 6 | [history_predictor.py](./history_predictor.py), [lstm_predictor.py](./lstm_predictor.py) | 推論 API |
| 7 | [learned_dynamics_wrappers.py](./learned_dynamics_wrappers.py) | augmented state の意味 |
| 8 | [acados_mpc.py](./acados_mpc.py), [learned_acados_mpc.py](./learned_acados_mpc.py) | NMPC |
| 9 | [learned_mppi.py](./learned_mppi.py) | サンプルベース制御 |
| 10 | [reference_manager.py](./reference_manager.py), [control_simulation.py](./control_simulation.py) | 閉ループ実験の土台 |
| 11 | [compare_control_sim.py](./compare_control_sim.py) | 実験の回し方 |

## 14. 理論と実装のズレを表す語彙

このセクションが、この repo を本当に使いこなすうえで重要です。

| 用語 | 意味 | 典型例 |
| --- | --- | --- |
| theory-implementation gap | 導出式と実際のコードの差 | 角度表現、clipping、有限 sample |
| model mismatch | 真のダイナミクスと learned model の差 | controller 内 rollout が真値とずれる |
| cost mismatch | 理論で考えた cost と実装の cost が違う | `theta` 誤差を想定していたのに `c,s` 誤差で実装する |
| constraint distortion | 制約 clipping により proposal 分布が歪むこと | theory MPPI の理想分布と実装がずれる |
| finite-horizon effect | horizon 有限で生じる差 | terminal cost の重みで挙動が変わる |
| finite-sample approximation | サンプル数有限による近似誤差 | MPPI の理論重みと実装重みの差 |
| warmup mismatch | LSTM hidden state が十分温まっていないこと | learned controller が不安定になる |
| reference mismatch | controller が見ている参照の進め方が想定と違うこと | `time_scroll` と `nearest_waypoint` の差 |
| representation mismatch | 同じ物理量を別表現で扱う差 | `theta` vs `(cos, sin)` |
| deployment gap | 学習時条件と制御時条件の差 | rollout 長、入力範囲、参照速度の違い |

## 15. 実装上のコツを表す語彙

| 用語 | 意味 | 実戦でのコツ |
| --- | --- | --- |
| minimal working baseline | 最小限で正しく動く基準実装 | まず厳密モデル baseline を通す |
| isolate the failure | 失敗箇所の切り分け | dataset, model, controller, reference を分けて見る |
| exact dynamics baseline | 真モデル版の比較対象 | learned controller の不調を model mismatch と切り分けられる |
| smoke test | 短いケースでの動作確認 | 長い実験の前に必ず回す |
| reproducibility | 実験再現性 | seed, checkpoint, CLI を揃える |
| hyperparameter provenance | どの値がどこ由来かを追える状態 | notebook の値を repo に移すときに重要 |
| ablation | 要素を 1 個ずつ消して比較すること | MPPI の不要要素削除に有効 |
| instrumentation | ログや図を増やして内部を観察すること | `ref_index_log`, `u_log`, `solve_times` など |
| stability margin | どれくらい乱れに耐えるかの余裕 | `Q`, `R`, noise_sigma, clipping が効く |
| controller aggressiveness | 制御が攻める度合い | `Q` を上げる、小さい temperature、弱い `R` で高まる |

## 16. この repo の MPPI を読むための語彙まとめ

今の `learned_mppi.py` を読むときは、次の 8 語を最初に押さえると早いです。

| 用語 | 最短の意味 |
| --- | --- |
| nominal | 今の最良入力列 |
| epsilon | nominal に足すノイズ |
| sample | ノイズを足して作った候補入力列 |
| rollout | 候補入力列をモデルに通して未来軌道を出すこと |
| temperature | サンプル重みの尖り具合 |
| gamma | `0=naive`, `1=theory` |
| clipping | 入力上下限で切る処理 |
| receding shift | nominal を左にずらして次ステップに持ち越す処理 |

## 17. この repo の acados を読むための語彙まとめ

| 用語 | 最短の意味 |
| --- | --- |
| OCP | 有限 horizon 最適化問題 |
| yref | 各 stage の参照値 |
| W | cost 重み行列 |
| `lbx == ubx == x0` | 初期状態固定 |
| SQP | 通常の反復解法 |
| SQP_RTI | 高速 1 反復版 |
| Gauss-Newton | least-squares 用のヘッセ近似 |
| LM regularization | 条件数を改善する正則化 |

## 18. 最後に覚えるべき語彙の連鎖

この repo を一文で読めるようになるための語彙の連鎖はこれです。

```text
nonholonomic unicycle
-> sincos state
-> identification dataset
-> rollout learning
-> predictor
-> augmented dynamics
-> MPC / MPPI
-> reference tracking
-> closed-loop evaluation
```

この連鎖が頭に入っていれば、
この repo だけでなく、かなり多くの learned control repo を読めるようになります。

## 19. 実験データ管理の語彙

| 用語 | この repo での意味 | 実務での使いどころ |
| --- | --- | --- |
| artifact | 実験の成果物全般 | `npz`, `json`, `png`, `gif`, `pth` をまとめて指す |
| raw artifact | 生ログ成果物 | `x_log`, `u_log` などを入れた `npz` |
| derived artifact | 生ログから派生した成果物 | summary, 図, GIF |
| serialization | メモリ上のデータを保存形式へ変換すること | `np.savez`, `json.dump`, `torch.save` |
| result dict | 結果を名前付きで持つ flat な辞書 | closed-loop result の基本設計 |
| flat dict | ネストの浅い辞書 | `np.savez(**result)` しやすい |
| metadata | 実験条件や説明情報 | `json` に向く |
| summary | 軽量な要約指標 | `rmse_xy`, `success_ratio`, `mean_solve_time` など |
| post-processing | シミュレーション後に図や指標を作る処理 | raw log 保存後に回す |
| decoupling raw and media | 生ログ保存と画像生成を分ける設計 | 可視化だけ直したい時に再計算を防ぐ |
| reproducible artifact | 後から同じ条件・同じログを再現できる成果物 | seed と config を残すことが重要 |
| experiment registry | 実験名と成果物パスの一覧 | JSON で残すと後処理しやすい |

## 20. 保存形式の語彙

| 用語 | 意味 | どれを使うべきか |
| --- | --- | --- |
| CSV | 表形式のテキスト保存 | 学習データ、参照軌道 |
| NPZ | 複数 NumPy 配列のバイナリ保存 | シミュレーションログの主役 |
| JSON | 辞書や軽量 summary の保存 | 指標・設定・成果物一覧 |
| PTH checkpoint | PyTorch モデル保存 | 学習済みモデル |
| PNG | 静止画 | 軌跡図、summary 図 |
| GIF | アニメーション | 追従過程の可視化 |
| BytesIO | メモリ上のバイトバッファ | figure を一時ファイルなしで画像配列へ変換する |

## 21. プロットと可視化の語彙

| 用語 | 意味 | 実務でのポイント |
| --- | --- | --- |
| summary figure | 複数指標をまとめた図 | 2x2 の subplot 構成が扱いやすい |
| XY figure | 平面軌跡図 | `set_aspect("equal")` を忘れない |
| frame | GIF の 1 枚分の画像 | 各 step の figure から作る |
| frame stride | フレーム間引き間隔 | GIF を軽くし見やすくする |
| figure-to-array | `matplotlib` の figure を画像配列へ変換する処理 | `BytesIO` + `imageio.imread` が実装しやすい |
| axis locking | 軸範囲固定 | GIF でカメラが暴れないようにする |
| media pipeline | raw log -> figure -> gif の流れ | 生ログを起点に再生成できるようにする |
| legend payload | legend に持たせる情報 | controller 名だけでなく `rmse` を入れると便利 |
| tight layout | ラベルや凡例の被りを減らす処理 | `plt.tight_layout()` |
| figure close | figure の明示クローズ | 大量 frame 生成時にメモリ節約 |

## 22. 実験 orchestration の語彙

| 用語 | 意味 | 実務でのポイント |
| --- | --- | --- |
| CLI surface | 外から変更可能な実験パラメータ群 | `argparse` で定義する |
| config plumbing | CLI -> 行列 -> controller 引数へ流す配管 | `build_weight_matrices(args)` など |
| dispatch table | 名前から実行関数を引く辞書 | `controller_map` が代表例 |
| controller registry | 実行可能 controller の登録集合 | 名前チェックにも使える |
| smoke test | ごく短い実行確認 | 長い比較の前に必須 |
| batch experiment | 複数 controller を同条件で一気に回すこと | `compare_control_sim.py` の役割 |
| save prefix | 成果物出力先の基底ディレクトリ | 実験群の整理に効く |
| run-to-plot workflow | 実行して保存し、その後でプロットする流れ | controller 計算と可視化を分離する |

## 23. データ構造設計の語彙

| 用語 | 意味 | 実務でのポイント |
| --- | --- | --- |
| list accumulation | ループ中は list に append するパターン | 最後に `np.asarray` する |
| copy-on-log | ログ時に `.copy()` すること | 参照共有事故を防ぐ |
| arrayification | list を最後に配列化すること | 性能と扱いやすさの両立 |
| named result fields | `x_log`, `u_log` のような名前付き項目 | tuple より保守しやすい |
| scalar summary field | `rmse_xy` のようなスカラー項目 | result dict に混ぜてよい |
| heterogeneous payload | 配列とスカラーが混じる結果辞書 | flat dict なら扱いやすい |
| log channel | ある観測量専用のログ | `status_log`, `solve_times`, `ref_index_log` など |
| diagnostic signal | デバッグ用の内部信号 | reference の停滞や solver の崩れを追うのに使う |

## 24. 実装の小技を表す語彙

| 用語 | 意味 | 実務でのポイント |
| --- | --- | --- |
| helper function | 単純だが何度も使う補助関数 | `_figure_to_ndarray`, `_step_iterator` など |
| adapter function | 入力形式を変換する関数 | `build_weight_matrices`, `batch_to_device` |
| padding for history | 履歴不足時の埋め草 | 制御開始直後に必要 |
| separation of concerns | 役割分離 | simulation, summary, plot, save を分ける |
| controller-agnostic post-processing | controller に依存しない後処理 | result dict の共通スキーマが必要 |
| lazy plotting | 必要になった時だけ図を作る | 重い実験では特に有効 |
| failure observability | 失敗原因を見える状態にすること | `status_log`, `ref_index_log`, `u_log` を残す |
