from __future__ import annotations
import numpy as np
import casadi
from abc import ABC, abstractmethod

# ==========================================
# 1. Segment Classes (The building blocks)
# ==========================================

class Segment(ABC):
    """
    軌道を構成する区間の基底クラス
    数値計算用ロジックと、CasADi数式生成ロジックの両方を持つ
    """
    def __init__(
        self,
        length: float,
        s_start: float,
        state_start: tuple[float,float,float,float],
    ):
        self.length = length
        self.s_start = s_start
        self.s_end = s_start + length
        # 始点状態(x,y,yaw,kappa)
        self.x0, self.y0, self.yaw0, self.k0 = state_start

    @property
    def end_state(self) -> tuple[float,float,float,float]:
        """このセグメントの終端の状態(Python数値計算)"""
        return self._calc_local_numeric(self.length)
    
    @abstractmethod
    def _calc_local_numeric(
        self,
        s_local: float,
    ) -> tuple[float,float,float,float]:
        """Python数値計算用: 始点からの距離 s_local における状態"""
        pass

    @abstractmethod
    def get_casadi_expr(
        self,
        s_global: casadi.MX,
    ) -> tuple[casadi.MX, casadi.MX, casadi.MX, casadi.MX]:
        """CasADiシンボリック生成用: グローバル距離 s_global における状態"""
        pass



class LineSegment(Segment):
    """直線区間"""
    def _calc_local_numeric(
            self,
            s: float,
    ) -> tuple[float, float, float, float]:
        # 解析解: 単純な三角関数
        return (
            self.x0 + s*np.cos(self.yaw0),
            self.y0 + s*np.sin(self.yaw0),
            self.yaw0,
            0.0,
        )
    
    def get_casadi_expr(
            self,
            s_global: casadi.MX,
    ) -> tuple[casadi.MX, casadi.MX, casadi.MX, casadi.MX]:
        s_local = s_global - self.s_start
        # 区間外の値をクランプ（安全策）
        s = casadi.fmax(0.0, casadi.fmin(s_local, self.length))

        return (
            self.x0 + s*casadi.cos(self.yaw0),
            self.y0 + s*casadi.sin(self.yaw0),
            self.yaw0,
            0.0,
        )
    


class ArcSegment(Segment):
    """円弧区間（一定曲率）"""
    def __init__(
            self,
            length: float,
            s_start: float,
            state_start: tuple[float, float, float, float],
            curvative: float,
    ):
        super().__init__(length, s_start, state_start)
        self.k = curvative

    def _calc_local_numeric(
            self,
            s: float,
    ) -> tuple[float, float, float, float]:
        # 曲率に応じたyaw角の変化
        yaw = self.yaw0 + self.k*s

        # 解析解: 円の方程式
        # ほぼ直線の場合はゼロ除算回避
        if abs(self.k) < 1e-9:
            return (
                self.x0 + s*np.cos(self.yaw0),
                self.y0 + s*np.sin(self.yaw0),
                yaw,
                self.k,
            )
        else:
            # 標準的な円の積分公式
            return (
                self.x0 + (np.sin(yaw)-np.sin(self.yaw0))/self.k,
                self.y0 - (np.cos(yaw)-np.cos(self.yaw0))/self.k,
                yaw,
                self.k,
            )
        
    def get_casadi_expr(
            self,
            s_global: casadi.MX,
    ) -> tuple[casadi.MX, casadi.MX, casadi.MX, casadi.MX]:
        s_local = s_global - self.s_start
        s = casadi.fmax(0.0, casadi.fmin(s_local, self.length))

        yaw = self.yaw0 + self.k*s

        # CasADiグラフ上では if_else を使ってゼロ除算回避も可能だが、
        # ArcSegmentを使う時点で k!=0 前提とする方が式が軽量になる
        x = self.x0 + (casadi.sin(yaw)-casadi.sin(self.yaw0))/self.k
        y = self.y0 - (casadi.cos(yaw)-casadi.cos(self.yaw0))/self.k

        return x, y, yaw, self.k
    

class ClothoidSegment(Segment):
    """緩和曲線 (曲率が線形変化)"""
    def __init__(self, length: float, s_start: float, state_start: tuple[float, float, float, float], k_end: float):
        super().__init__(length, s_start, state_start)
        self.k_start = self.k0
        self.k_end = k_end
        self.dk = (k_end - self.k0) / length # 曲率の変化率

    def _calc_local_numeric(self, s: float) -> tuple[float, float, float, float]:
        # Python側は高精度に計算したいので台形則で数値積分する
        steps = 50 # 数値計算用は細かく
        dt = s / max(1, steps)
        
        x_acc, y_acc = 0.0, 0.0
        
        # 簡易積分ループ
        for i in range(steps):
            t_mid = dt * (i + 0.5)
            # その瞬間のYaw角
            ang = self.yaw0 + self.k_start * t_mid + 0.5 * self.dk * t_mid**2
            x_acc += np.cos(ang)
            y_acc += np.sin(ang)
            
        x = self.x0 + x_acc * dt
        y = self.y0 + y_acc * dt
        
        # YawとCurvatureは解析的
        k = self.k_start + self.dk * s
        yaw = self.yaw0 + self.k_start * s + 0.5 * self.dk * s**2
        
        return x, y, yaw, k

    def get_casadi_expr(self, s_global: casadi.MX) -> tuple[casadi.MX, casadi.MX, casadi.MX, casadi.MX]:
        """CasADi用: フレネル積分の代わりに固定ステップのリーマン和を展開する"""
        s_local = s_global - self.s_start
        s = casadi.fmax(0.0, casadi.fmin(s_local, self.length))

        # 1. Curvature & Yaw (厳密解)
        k = self.k_start + self.dk * s
        yaw = self.yaw0 + self.k_start * s + 0.5 * self.dk * s**2

        # 2. Position (数値積分の展開)
        # CasADiの式の中にforループを展開して埋め込む
        N_STEPS = 10 
        dt = s / N_STEPS
        
        x_acc = 0
        y_acc = 0
        
        for i in range(N_STEPS):
            t_mid = dt * (i + 0.5)
            # 積分中の角度
            ang = self.yaw0 + self.k_start * t_mid + 0.5 * self.dk * t_mid**2
            x_acc += casadi.cos(ang)
            y_acc += casadi.sin(ang)
            
        x = self.x0 + x_acc * dt
        y = self.y0 + y_acc * dt
        
        return x, y, yaw, k
    


# ==========================================
# 2. TrackBuilder Class (The Manager)
# ==========================================

class TrackBuilder:
    def __init__(self):
        self.segments: list[Segment] = []
        # 初期状態（x=0, y=0, yaw=0, k=0）からスタート
        self.current_s: float = 0.0
        self.current_state: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def _update_state_from_segment(
            self,
            segment: Segment
    ) -> None:
        """セグメントを追加した後、ビルダーの現在位置(始点)を更新する"""
        self.current_state = segment.end_state
        self.current_s = segment.s_end

    def add_straight(
            self,
            length: float,
    ) -> TrackBuilder:
        if length <= 1e-6: return self

        seg = LineSegment(length, self.current_s, self.current_state)
        self.segments.append(seg)
        self._update_state_from_segment(seg)
        return self
    
    def add_curve(
            self,
            radius: float,
            angle_deg: float,
            turn_left: bool = True,
    ) -> TrackBuilder:
        if radius <=1e-6 or angle_deg <= 1e-6: return self

        angle_rad = np.deg2rad(angle_deg)
        length = radius * angle_rad
        k = 1.0/radius if turn_left else -1.0/radius

        seg = ArcSegment(length, self.current_s, self.current_state, k)
        self.segments.append(seg)
        self._update_state_from_segment(seg)
        return self
    
    def add_clothoid(
            self,
            length: float,
            k_end: float
    ) -> TrackBuilder:
        if length <= 1e-6: return self
        
        seg = ClothoidSegment(length, self.current_s, self.current_state, k_end)
        self.segments.append(seg)
        self._update_state_from_segment(seg)
        return self
    
    def export_casadi_function(
            self,
            func_name: str = "track_func",
    ) -> casadi.Function:
        """
        CasADi関数(MXグラフ)を生成して返す
        Args:
            func_name: CasADi関数の名前
        Returns:
            Function: f(s) -> [x, y, yaw, kappa]
        """
        s_sym = casadi.MX.sym("s")

        # デフォルト値（範囲外の場合）
        # 始点以前なら始点(0)、終点以降なら終点の値を保持する様にする
        if not self.segments:
            return casadi.Function(func_name,[s_sym],[0,0,0,0])
        
        # 最終状態の取得（範囲外 s>s_max のとき用）
        end_seg = self.segments[-1]
        x_final, y_final, yaw_final, k_final = end_seg.get_casadi_expr(casadi.MX(end_seg.s_end))

        # 変数の初期化（最初は「終点以降」）のケースが入っている
        x_out = x_final
        y_out = y_final
        yaw_out = yaw_final
        k_out = k_final

        # 逆順にループして、if_elseの層で包んでいく
        # f(s) = if (s in Seg_i) then Expr_i else (Prev_Result)
        for seg in reversed(self.segments):
            # このセグメントの数式
            x_s, y_s, yaw_s, k_s = seg.get_casadi_expr(s_sym)

            # 範囲設定（s<start <= s <= s_end）
            condition = casadi.logic_and(s_sym >= seg.s_start, s_sym < seg.s_end)

            x_out = casadi.if_else(condition, x_s, x_out)
            y_out = casadi.if_else(condition, y_s, y_out)
            yaw_out = casadi.if_else(condition, yaw_s, yaw_out)
            k_out = casadi.if_else(condition, k_s, k_out)

        # 始点以前（s<0）のガード：始点（0,0,0,0）を返すか、直線の延長とするか
        # ここでは0クランプ
        mask_under = (s_sym < 0)
        x_out = casadi.if_else(mask_under, 0, x_out)
        y_out = casadi.if_else(mask_under, 0, y_out)
        # yaw, k は0とは限らないが、簡単のため始点0と仮定

        return casadi.Function(func_name, [s_sym], [x_out, y_out, yaw_out, k_out],
                               ["s"], ["x", "y", "yaw", "kappa"])
    
    def get_numeric_arrays(
            self,
            ds: float = 0.1
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """デバッグ・プロット用に全点列を生成して返す"""
        s_arr = np.arange(0, self.current_s+ds/100, ds)

        # 簡易的にCasADi関数を作って呼ぶ（整合性確認のため）
        f_casadi = self.export_casadi_function("temp")
        # mapを使って一括計算
        res = f_casadi.map(len(s_arr))(s_arr)

        return (
            s_arr,
            res[0].full().flatten(),  # x
            res[1].full().flatten(),  # y
            res[2].full().flatten(),  # yaw
            res[3].full().flatten(),  # k
        )
    
    def get_numeric_arrays_sincos(
            self,
            ds: float = 0.1
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """s, x, y, cos(yaw), sin(yaw), kappa の配列を返す（プロットや数値計算用）"""
        s_arr = np.arange(0, self.current_s+ds/100, ds)

        f_casadi = self.export_casadi_function("temp")
        res = f_casadi.map(len(s_arr))(s_arr)

        yaw_arr = res[2].full().flatten()
        return (
            s_arr,
            res[0].full().flatten(),  # x
            res[1].full().flatten(),  # y
            np.cos(yaw_arr),          # cos(yaw)
            np.sin(yaw_arr),          # sin(yaw)
            res[3].full().flatten(),  # k
    )
