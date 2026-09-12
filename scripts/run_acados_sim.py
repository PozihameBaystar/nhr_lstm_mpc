try:
    import scripts._bootstrap  # noqa: F401
except ModuleNotFoundError:
    import _bootstrap  # noqa: F401

import os

import matplotlib.pyplot as plt
import numpy as np

from nhr_lstm_mpc.control.acados_mpc import AcadosNHRMPC
from nhr_lstm_mpc.dynamics.unicycle import ss_disc_sincos_nhr
from nhr_lstm_mpc.reference.reference_manager import ReferenceManager


def resolve_reference_index(ref_manager, step_index, x_current, reference_mode, prev_ref_index, reference_search_window):
    if reference_mode == "time_scroll":
        return int(step_index)
    if reference_mode == "nearest_waypoint":
        return ref_manager.get_forward_window_nearest_index(
            prev_index=prev_ref_index,
            state=x_current,
            search_window=reference_search_window,
            allow_stay=False,
        )
    raise ValueError(f"unknown reference_mode: {reference_mode}")


def main():
    ref_path = "./track_data/track_data.csv"
    control_dt = 0.2
    horizon = 15
    nlp_solver_type = "SQP"
    reference_mode = "time_scroll"
    reference_search_window = 80
    u_min = np.array([-2.0, -1.0])
    u_max = np.array([2.0, 1.0])

    ref_manager = ReferenceManager(ref_path, dt=control_dt)
    mpc = AcadosNHRMPC(
        dt=control_dt,
        horizon=horizon,
        Q=np.diag([20.0, 20.0, 5.0, 5.0]),
        R=np.diag([0.1, 0.1]),
        Qf=np.diag([40.0, 40.0, 10.0, 10.0]),
        u_min=u_min,
        u_max=u_max,
        nlp_solver_type=nlp_solver_type,
    )

    x = ref_manager.get_state(0)
    x[:2] += np.array([0.05, -0.05])
    ref_index = 0
    ref_index = resolve_reference_index(ref_manager, 0, x, reference_mode, ref_index, reference_search_window)

    x_log = [x.copy()]
    x_ref_log = [ref_manager.get_state(ref_index)]
    u_log = []
    err_log = []
    status_log = []

    sim_steps = len(ref_manager) - 1

    for k in range(sim_steps):
        ref_index = resolve_reference_index(
            ref_manager, k, x, reference_mode, ref_index, reference_search_window
        )
        x_ref_window, u_ref_window = ref_manager.get_window(ref_index, horizon)
        x_ref_next = ref_manager.get_state(ref_index + 1)
        sol = mpc.solve(x, x_ref_window, u_ref_window)
        u = np.clip(sol["u0"], u_min, u_max)
        x = ss_disc_sincos_nhr(x, u, control_dt)

        x_log.append(x.copy())
        x_ref_log.append(x_ref_next)
        u_log.append(u.copy())
        err_log.append(x[:2] - x_ref_next[:2])
        status_log.append(sol["status"])

    x_log = np.asarray(x_log)
    x_ref_log = np.asarray(x_ref_log)
    u_log = np.asarray(u_log)
    err_log = np.asarray(err_log)

    os.makedirs("./simulation_logs", exist_ok=True)
    np.savez(
        "./simulation_logs/time_sync_acados.npz",
        x_log=x_log,
        x_ref_log=x_ref_log,
        u_log=u_log,
        err_log=err_log,
        status_log=np.asarray(status_log),
    )

    rmse_xy = np.sqrt(np.mean(np.sum((x_log[:, :2] - x_ref_log[:, :2]) ** 2, axis=1)))
    success_ratio = sum(status == "success" for status in status_log) / max(len(status_log), 1)
    print(f"XY RMSE: {rmse_xy:.6f} m")
    print(f"Solver success ratio: {success_ratio:.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(x_ref_log[:, 0], x_ref_log[:, 1], label="reference")
    axes[0, 0].plot(x_log[:, 0], x_log[:, 1], label="plant")
    axes[0, 0].set_title("XY trajectory")
    axes[0, 0].set_xlabel("x [m]")
    axes[0, 0].set_ylabel("y [m]")
    axes[0, 0].set_aspect("equal")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    axes[0, 1].plot(np.linalg.norm(x_log[:, :2] - x_ref_log[:, :2], axis=1))
    axes[0, 1].set_title("Position error norm")
    axes[0, 1].set_xlabel("step")
    axes[0, 1].set_ylabel("error [m]")
    axes[0, 1].grid(True)

    axes[1, 0].plot(u_log[:, 0], label="v")
    axes[1, 0].plot(u_log[:, 1], label="omega")
    axes[1, 0].set_title("Control input")
    axes[1, 0].set_xlabel("step")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    axes[1, 1].plot(x_log[:, 2], label="c")
    axes[1, 1].plot(x_log[:, 3], label="s")
    axes[1, 1].plot(x_ref_log[:, 2], "--", label="c_ref")
    axes[1, 1].plot(x_ref_log[:, 3], "--", label="s_ref")
    axes[1, 1].set_title("Orientation state")
    axes[1, 1].set_xlabel("step")
    axes[1, 1].grid(True)
    axes[1, 1].legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
