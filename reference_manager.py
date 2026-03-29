import numpy as np
import pandas as pd


class ReferenceManager:
    def __init__(self, csv_path, dt):
        data = pd.read_csv(csv_path, skipinitialspace=True)
        data.columns = data.columns.str.strip()

        self.X_ref = data[["x", "y", "c", "s"]].to_numpy(dtype=np.float64)
        self.dt = float(dt)
        self.U_ref = self._estimate_inputs(self.X_ref, self.dt)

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
        return len(self.X_ref)

    def get_state(self, index):
        idx = int(np.clip(index, 0, len(self.X_ref) - 1))
        return self.X_ref[idx].copy()

    def get_input(self, index):
        idx = int(np.clip(index, 0, len(self.U_ref) - 1))
        return self.U_ref[idx].copy()

    def get_window(self, index, horizon):
        indices = np.arange(index, index + horizon + 1)
        indices = np.clip(indices, 0, len(self.X_ref) - 1)

        x_window = self.X_ref[indices].copy()
        u_window = self.U_ref[indices[:-1]].copy()
        return x_window, u_window
