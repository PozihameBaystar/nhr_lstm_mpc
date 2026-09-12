import numpy as np
import pandas as pd


class ReferenceManager:
    def __init__(self, csv_path, dt, num_laps=1):
        data = pd.read_csv(csv_path, skipinitialspace=True)
        data.columns = data.columns.str.strip()

        self.X_ref = data[["x", "y", "c", "s"]].to_numpy(dtype=np.float64)
        self.dt = float(dt)
        self.U_ref = self._estimate_inputs(self.X_ref, self.dt)
        self.num_laps = max(int(num_laps), 1)
        self._n = len(self.X_ref)  # 1周分の点数

    @staticmethod
    def _estimate_inputs(X_ref, dt):
        if len(X_ref) == 0:
            return np.zeros((0, 2), dtype=np.float64)

        if len(X_ref) == 1:
            return np.zeros((1, 2), dtype=np.float64)

        delta_pos = X_ref[1:, :2] - X_ref[:-1, :2]
        heading = X_ref[:-1, 2:4]
        v_ref = np.sum(delta_pos * heading, axis=1) / dt

        c0 = X_ref[:-1, 2]
        s0 = X_ref[:-1, 3]
        c1 = X_ref[1:, 2]
        s1 = X_ref[1:, 3]
        delta_yaw = np.arctan2(s1 * c0 - c1 * s0, c1 * c0 + s1 * s0)
        omega_ref = delta_yaw / dt

        U_ref = np.column_stack((v_ref, omega_ref))
        return np.vstack((U_ref, U_ref[-1]))

    def __len__(self):
        # num_laps 周分の総ステップ数を返す
        return self._n * self.num_laps

    def get_state(self, index):
        # 周回折り返し: index % _n で1周分に写像
        # ただし全周回を超えたら最終点に固定
        index = int(np.clip(index, 0, len(self) - 1))
        idx = index % self._n
        return self.X_ref[idx].copy()

    def get_input(self, index):
        index = int(np.clip(index, 0, len(self) - 1))
        idx = index % self._n
        return self.U_ref[idx].copy()

    def get_window(self, index, horizon):
        indices = np.arange(index, index + horizon + 1)
        # 全周回を超えた分は最終点に固定、その前は折り返し
        total = len(self)
        indices_clipped = np.clip(indices, 0, total - 1)
        indices_wrapped = indices_clipped % self._n

        x_window = self.X_ref[indices_wrapped].copy()
        u_window = self.U_ref[indices_wrapped[:-1]].copy()
        return x_window, u_window

    def get_forward_window_nearest_index(self, prev_index, state, search_window, allow_stay=False):
        prev_index = int(np.clip(prev_index, 0, len(self) - 1))
        search_window = max(int(search_window), 0)
        state = np.asarray(state, dtype=np.float64).reshape(-1)
        if state.shape[0] < 2:
            raise ValueError("state must contain at least x and y")

        start_index = prev_index if allow_stay else min(prev_index + 1, len(self) - 1)
        end_index = min(prev_index + search_window, len(self) - 1)
        if end_index < start_index:
            end_index = start_index
        candidate_indices = np.arange(start_index, end_index + 1, dtype=np.int64)
        candidate_wrapped = candidate_indices % self._n

        delta = self.X_ref[candidate_wrapped, :2] - state[:2][None, :]
        dist_sq = np.einsum("ij,ij->i", delta, delta)
        best_local = int(np.argmin(dist_sq))
        return int(candidate_indices[best_local])
