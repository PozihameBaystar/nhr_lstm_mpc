import os
import time

import numpy as np

from acados_mpc import AcadosNHRMPC
from history_predictor import HistoryPredictor
from learned_acados_mpc import AcadosLearnedMPC
from learned_control_utils import (
    build_history_augmented_state,
    build_lstm_augmented_state,
    extract_history_sequences,
    extract_lstm_warmup_sequences,
    save_closed_loop_result,
    summarize_closed_loop,
)
from learned_dynamics_wrappers import HistoryAugmentedDynamics, LSTMAugmentedDynamics
from learned_mppi import HistoryMPPIController, LSTMMPPIController
from lstm_predictor import LSTMPredictor
from nhr_function import ss_disc_sincos_nhr
from reference_manager import ReferenceManager


DEFAULT_Q = np.diag([20.0, 20.0, 5.0, 5.0])
DEFAULT_R = np.diag([0.1, 0.1])
DEFAULT_QF = np.diag([40.0, 40.0, 10.0, 10.0])
DEFAULT_U_MIN = np.array([-2.0, -1.0], dtype=np.float64)
DEFAULT_U_MAX = np.array([2.0, 1.0], dtype=np.float64)


def get_default_initial_state(ref_manager):
    x0 = ref_manager.get_state(0)
    x0[:2] += np.array([0.05, -0.05])
    return x0


def run_baseline_acados_sim(
    ref_path="./track_data/track_data.csv",
    control_dt=0.05,
    horizon=20,
    Q=DEFAULT_Q,
    R=DEFAULT_R,
    Qf=DEFAULT_QF,
    u_min=DEFAULT_U_MIN,
    u_max=DEFAULT_U_MAX,
    save_path=None,
    max_steps=None,
    num_laps=1,
):
    ref_manager = ReferenceManager(ref_path, dt=control_dt, num_laps=num_laps)
    controller = AcadosNHRMPC(
        dt=control_dt,
        horizon=horizon,
        Q=Q,
        R=R,
        Qf=Qf,
        u_min=u_min,
        u_max=u_max,
        code_export_directory="acados_generated/nhr_sincos_baseline",
    )

    x = get_default_initial_state(ref_manager)
    x_log = [x.copy()]
    x_ref_log = [ref_manager.get_state(0)]
    u_log = []
    err_log = []
    status_log = []
    solve_times = []

    sim_steps = len(ref_manager) - 1 if max_steps is None else min(int(max_steps), len(ref_manager) - 1)
    for k in range(sim_steps):
        x_ref_window, u_ref_window = ref_manager.get_window(k, horizon)
        tic = time.perf_counter()
        sol = controller.solve(x, x_ref_window, u_ref_window)
        solve_time = time.perf_counter() - tic

        u = np.clip(sol["u0"], u_min, u_max)
        x = ss_disc_sincos_nhr(x, u, control_dt)

        x_log.append(x.copy())
        x_ref_log.append(ref_manager.get_state(k + 1))
        u_log.append(u.copy())
        err_log.append(x[:2] - x_ref_window[0, :2])
        status_log.append(sol["status"])
        solve_times.append(solve_time)

    result = {
        "name": "baseline_acados",
        "x_log": np.asarray(x_log),
        "x_ref_log": np.asarray(x_ref_log),
        "u_log": np.asarray(u_log),
        "err_log": np.asarray(err_log),
        "status_log": np.asarray(status_log),
        "solve_times": np.asarray(solve_times),
    }
    result.update(summarize_closed_loop(result["x_log"], result["x_ref_log"], status_log, solve_times))

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        save_closed_loop_result(save_path, **result)

    return result


def run_history_acados_sim(
    checkpoint_path="./checkpoints/history_mlp_model.pth",
    ref_path="./track_data/track_data.csv",
    control_dt=0.05,
    horizon=20,
    Q=DEFAULT_Q,
    R=DEFAULT_R,
    Qf=DEFAULT_QF,
    u_min=DEFAULT_U_MIN,
    u_max=DEFAULT_U_MAX,
    save_path=None,
    max_steps=None,
    num_laps=1,
):
    ref_manager = ReferenceManager(ref_path, dt=control_dt, num_laps=num_laps)
    predictor = HistoryPredictor(checkpoint_path)
    wrapper = HistoryAugmentedDynamics(checkpoint_path)
    controller = AcadosLearnedMPC(
        wrapper=wrapper,
        dt=control_dt,
        horizon=horizon,
        Q=Q,
        R=R,
        Qf=Qf,
        u_min=u_min,
        u_max=u_max,
        code_export_directory="acados_generated/history_mlp_mpc",
    )

    history_steps = predictor.config["history_steps"]
    x = get_default_initial_state(ref_manager)
    state_log = [x.copy()]
    input_log = []

    x_log = [x.copy()]
    x_ref_log = [ref_manager.get_state(0)]
    u_log = []
    err_log = []
    status_log = []
    solve_times = []

    sim_steps = len(ref_manager) - 1 if max_steps is None else min(int(max_steps), len(ref_manager) - 1)
    for k in range(sim_steps):
        z0 = build_history_augmented_state(state_log, input_log, history_steps, u_dim=2)
        x_ref_window, u_ref_window = ref_manager.get_window(k, horizon)
        sol = controller.solve(z0, x_ref_window, u_ref_window)

        u = np.clip(sol["u0"], u_min, u_max)
        x = ss_disc_sincos_nhr(x, u, control_dt)

        state_log.append(x.copy())
        input_log.append(u.copy())
        x_log.append(x.copy())
        x_ref_log.append(ref_manager.get_state(k + 1))
        u_log.append(u.copy())
        err_log.append(x[:2] - x_ref_window[0, :2])
        status_log.append(sol["status"])
        solve_times.append(sol["solve_time"])

    result = {
        "name": "history_mlp_acados",
        "x_log": np.asarray(x_log),
        "x_ref_log": np.asarray(x_ref_log),
        "u_log": np.asarray(u_log),
        "err_log": np.asarray(err_log),
        "status_log": np.asarray(status_log),
        "solve_times": np.asarray(solve_times),
    }
    result.update(summarize_closed_loop(result["x_log"], result["x_ref_log"], status_log, solve_times))

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        save_closed_loop_result(save_path, **result)

    return result


def run_lstm_acados_sim(
    checkpoint_path="./checkpoints/lstm_model.pth",
    ref_path="./track_data/track_data.csv",
    control_dt=0.05,
    horizon=20,
    Q=DEFAULT_Q,
    R=DEFAULT_R,
    Qf=DEFAULT_QF,
    u_min=DEFAULT_U_MIN,
    u_max=DEFAULT_U_MAX,
    save_path=None,
    max_steps=None,
    num_laps=1,
):
    ref_manager = ReferenceManager(ref_path, dt=control_dt, num_laps=num_laps)
    predictor = LSTMPredictor(checkpoint_path)
    wrapper = LSTMAugmentedDynamics(checkpoint_path)
    controller = AcadosLearnedMPC(
        wrapper=wrapper,
        dt=control_dt,
        horizon=horizon,
        Q=Q,
        R=R,
        Qf=Qf,
        u_min=u_min,
        u_max=u_max,
        code_export_directory="acados_generated/lstm_mpc",
    )

    x = get_default_initial_state(ref_manager)
    state_log = [x.copy()]
    input_log = []

    x_log = [x.copy()]
    x_ref_log = [ref_manager.get_state(0)]
    u_log = []
    err_log = []
    status_log = []
    solve_times = []

    sim_steps = len(ref_manager) - 1 if max_steps is None else min(int(max_steps), len(ref_manager) - 1)
    for k in range(sim_steps):
        z0 = build_lstm_augmented_state(state_log, input_log, predictor)
        x_ref_window, u_ref_window = ref_manager.get_window(k, horizon)
        sol = controller.solve(z0, x_ref_window, u_ref_window)

        u = np.clip(sol["u0"], u_min, u_max)
        x = ss_disc_sincos_nhr(x, u, control_dt)

        state_log.append(x.copy())
        input_log.append(u.copy())
        x_log.append(x.copy())
        x_ref_log.append(ref_manager.get_state(k + 1))
        u_log.append(u.copy())
        err_log.append(x[:2] - x_ref_window[0, :2])
        status_log.append(sol["status"])
        solve_times.append(sol["solve_time"])

    result = {
        "name": "lstm_acados",
        "x_log": np.asarray(x_log),
        "x_ref_log": np.asarray(x_ref_log),
        "u_log": np.asarray(u_log),
        "err_log": np.asarray(err_log),
        "status_log": np.asarray(status_log),
        "solve_times": np.asarray(solve_times),
    }
    result.update(summarize_closed_loop(result["x_log"], result["x_ref_log"], status_log, solve_times))

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        save_closed_loop_result(save_path, **result)

    return result


def run_history_mppi_sim(
    checkpoint_path="./checkpoints/history_mlp_model.pth",
    ref_path="./track_data/track_data.csv",
    control_dt=0.05,
    horizon=20,
    Q=DEFAULT_Q,
    R=DEFAULT_R,
    Qf=DEFAULT_QF,
    u_min=DEFAULT_U_MIN,
    u_max=DEFAULT_U_MAX,
    num_samples=512,
    num_iterations=4,
    temperature=10.0,
    noise_sigma=None,
    warm_start_mix=0.8,
    seed=0,
    device="cpu",
    save_path=None,
    max_steps=None,
    num_laps=1,
):
    ref_manager = ReferenceManager(ref_path, dt=control_dt, num_laps=num_laps)
    controller = HistoryMPPIController(
        checkpoint_path=checkpoint_path,
        horizon=horizon,
        Q=Q,
        R=R,
        Qf=Qf,
        u_min=u_min,
        u_max=u_max,
        num_samples=num_samples,
        num_iterations=num_iterations,
        temperature=temperature,
        noise_sigma=noise_sigma,
        warm_start_mix=warm_start_mix,
        seed=seed,
        device=device,
    )

    history_steps = controller.predictor.config["history_steps"]
    x = get_default_initial_state(ref_manager)
    state_log = [x.copy()]
    input_log = []

    x_log = [x.copy()]
    x_ref_log = [ref_manager.get_state(0)]
    u_log = []
    err_log = []
    status_log = []
    solve_times = []

    sim_steps = len(ref_manager) - 1 if max_steps is None else min(int(max_steps), len(ref_manager) - 1)
    for k in range(sim_steps):
        x_hist, u_hist = extract_history_sequences(state_log, input_log, history_steps, u_dim=2)
        x_ref_window, u_ref_window = ref_manager.get_window(k, horizon)
        sol = controller.solve(x_hist, u_hist, x_ref_window, u_ref_window)

        u = np.clip(sol["u0"], u_min, u_max)
        x = ss_disc_sincos_nhr(x, u, control_dt)

        state_log.append(x.copy())
        input_log.append(u.copy())
        x_log.append(x.copy())
        x_ref_log.append(ref_manager.get_state(k + 1))
        u_log.append(u.copy())
        err_log.append(x[:2] - x_ref_window[0, :2])
        status_log.append(sol["status"])
        solve_times.append(sol["solve_time"])

    result = {
        "name": "history_mlp_mppi",
        "x_log": np.asarray(x_log),
        "x_ref_log": np.asarray(x_ref_log),
        "u_log": np.asarray(u_log),
        "err_log": np.asarray(err_log),
        "status_log": np.asarray(status_log),
        "solve_times": np.asarray(solve_times),
    }
    result.update(summarize_closed_loop(result["x_log"], result["x_ref_log"], status_log, solve_times))

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        save_closed_loop_result(save_path, **result)

    return result


def run_lstm_mppi_sim(
    checkpoint_path="./checkpoints/lstm_model.pth",
    ref_path="./track_data/track_data.csv",
    control_dt=0.05,
    horizon=20,
    Q=DEFAULT_Q,
    R=DEFAULT_R,
    Qf=DEFAULT_QF,
    u_min=DEFAULT_U_MIN,
    u_max=DEFAULT_U_MAX,
    num_samples=512,
    num_iterations=4,
    temperature=10.0,
    noise_sigma=None,
    warm_start_mix=0.8,
    seed=0,
    device="cpu",
    save_path=None,
    max_steps=None,
    num_laps=1,
):
    ref_manager = ReferenceManager(ref_path, dt=control_dt, num_laps=num_laps)
    controller = LSTMMPPIController(
        checkpoint_path=checkpoint_path,
        horizon=horizon,
        Q=Q,
        R=R,
        Qf=Qf,
        u_min=u_min,
        u_max=u_max,
        num_samples=num_samples,
        num_iterations=num_iterations,
        temperature=temperature,
        noise_sigma=noise_sigma,
        warm_start_mix=warm_start_mix,
        seed=seed,
        device=device,
    )

    x = get_default_initial_state(ref_manager)
    state_log = [x.copy()]
    input_log = []

    x_log = [x.copy()]
    x_ref_log = [ref_manager.get_state(0)]
    u_log = []
    err_log = []
    status_log = []
    solve_times = []

    warmup_steps = controller.predictor.config["warmup_steps"]
    hidden_dim = controller.predictor.config["hidden_dim"]

    sim_steps = len(ref_manager) - 1 if max_steps is None else min(int(max_steps), len(ref_manager) - 1)
    for k in range(sim_steps):
        x_curr = np.asarray(state_log[-1], dtype=np.float32)
        x_warm, u_warm = extract_lstm_warmup_sequences(state_log, input_log, warmup_steps, u_dim=2)
        if warmup_steps > 0:
            h0, c0 = controller.predictor.warmup(x_warm, u_warm)
        else:
            h0 = np.zeros(hidden_dim, dtype=np.float32)
            c0 = np.zeros(hidden_dim, dtype=np.float32)

        x_ref_window, u_ref_window = ref_manager.get_window(k, horizon)
        sol = controller.solve(x_curr, h0, c0, x_ref_window, u_ref_window)

        u = np.clip(sol["u0"], u_min, u_max)
        x = ss_disc_sincos_nhr(x, u, control_dt)

        state_log.append(x.copy())
        input_log.append(u.copy())
        x_log.append(x.copy())
        x_ref_log.append(ref_manager.get_state(k + 1))
        u_log.append(u.copy())
        err_log.append(x[:2] - x_ref_window[0, :2])
        status_log.append(sol["status"])
        solve_times.append(sol["solve_time"])

    result = {
        "name": "lstm_mppi",
        "x_log": np.asarray(x_log),
        "x_ref_log": np.asarray(x_ref_log),
        "u_log": np.asarray(u_log),
        "err_log": np.asarray(err_log),
        "status_log": np.asarray(status_log),
        "solve_times": np.asarray(solve_times),
    }
    result.update(summarize_closed_loop(result["x_log"], result["x_ref_log"], status_log, solve_times))

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        save_closed_loop_result(save_path, **result)

    return result
