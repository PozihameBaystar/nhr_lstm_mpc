import os
import time

import numpy as np
from tqdm import tqdm

from nhr_lstm_mpc.control.acados_mpc import AcadosNHRMPC
from nhr_lstm_mpc.predictors.history import HistoryPredictor
from nhr_lstm_mpc.control.learned_acados_mpc import AcadosLearnedMPC
from nhr_lstm_mpc.utils.control import (
    build_history_augmented_state,
    build_lstm_augmented_state,
    extract_history_sequences,
    extract_lstm_warmup_sequences,
    save_closed_loop_result,
    summarize_closed_loop,
)
from nhr_lstm_mpc.control.learned_dynamics_wrappers import HistoryAugmentedDynamics, LSTMAugmentedDynamics
from nhr_lstm_mpc.control.learned_mppi import BaselineMPPIController, HistoryMPPIController, LSTMMPPIController, TransformerMPPIController
from nhr_lstm_mpc.predictors.transformer import TransformerPredictor
from nhr_lstm_mpc.predictors.lstm import LSTMPredictor
from nhr_lstm_mpc.dynamics.unicycle import ss_disc_sincos_nhr
from nhr_lstm_mpc.reference.reference_manager import ReferenceManager


DEFAULT_Q = np.diag([20.0, 20.0, 5.0, 5.0])
DEFAULT_R = np.diag([0.1, 0.1])
DEFAULT_QF = np.diag([40.0, 40.0, 10.0, 10.0])
DEFAULT_U_MIN = np.array([-2.0, -1.0], dtype=np.float64)
DEFAULT_U_MAX = np.array([2.0, 1.0], dtype=np.float64)


def get_default_initial_state(ref_manager):
    x0 = ref_manager.get_state(0)
    x0[:2] += np.array([0.05, -0.05])
    return x0


def _input_target_window(u_ref_window, use_reference_input):
    if use_reference_input:
        return u_ref_window
    return np.zeros_like(u_ref_window)


def _step_iterator(sim_steps, desc, show_progress):
    if show_progress:
        return tqdm(range(sim_steps), desc=desc, dynamic_ncols=True, leave=False)
    return range(sim_steps)


def _resolve_reference_index(ref_manager, step_index, x_current, reference_mode, prev_ref_index, reference_search_window):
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


def _get_reference_bundle(ref_manager, step_index, x_current, horizon, reference_mode, prev_ref_index, reference_search_window):
    ref_index = _resolve_reference_index(
        ref_manager,
        step_index,
        x_current,
        reference_mode,
        prev_ref_index,
        reference_search_window,
    )
    x_ref_window, u_ref_window = ref_manager.get_window(ref_index, horizon)
    x_ref_current = ref_manager.get_state(ref_index)
    x_ref_next = ref_manager.get_state(ref_index + 1)
    return ref_index, x_ref_window, u_ref_window, x_ref_current, x_ref_next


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
    acados_nlp_solver_type="SQP",
    use_reference_input=False,
    show_progress=False,
    reference_mode="time_scroll",
    reference_search_window=80,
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
        nlp_solver_type=acados_nlp_solver_type,
    )

    x = get_default_initial_state(ref_manager)
    ref_index = 0
    ref_index, _, _, x_ref_init, _ = _get_reference_bundle(
        ref_manager, 0, x, horizon, reference_mode, ref_index, reference_search_window
    )
    x_log = [x.copy()]
    x_ref_log = [x_ref_init]
    ref_index_log = [ref_index]
    u_log = []
    err_log = []
    status_log = []
    solve_times = []

    sim_steps = len(ref_manager) - 1 if max_steps is None else min(int(max_steps), len(ref_manager) - 1)
    for k in _step_iterator(sim_steps, "baseline_acados", show_progress):
        ref_index, x_ref_window, u_ref_window, _, x_ref_next = _get_reference_bundle(
            ref_manager, k, x, horizon, reference_mode, ref_index, reference_search_window
        )
        u_cost_window = _input_target_window(u_ref_window, use_reference_input)
        tic = time.perf_counter()
        sol = controller.solve(x, x_ref_window, u_cost_window)
        solve_time = time.perf_counter() - tic

        u = np.clip(sol["u0"], u_min, u_max)
        x = ss_disc_sincos_nhr(x, u, control_dt)

        x_log.append(x.copy())
        x_ref_log.append(x_ref_next)
        ref_index_log.append(ref_index)
        u_log.append(u.copy())
        err_log.append(x[:2] - x_ref_next[:2])
        status_log.append(sol["status"])
        solve_times.append(solve_time)

    result = {
        "name": "baseline_acados",
        "x_log": np.asarray(x_log),
        "x_ref_log": np.asarray(x_ref_log),
        "ref_index_log": np.asarray(ref_index_log),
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


def run_baseline_mppi_sim(
    ref_path="./track_data/track_data.csv",
    control_dt=0.05,
    horizon=20,
    Q=DEFAULT_Q,
    R=DEFAULT_R,
    Qf=DEFAULT_QF,
    u_min=DEFAULT_U_MIN,
    u_max=DEFAULT_U_MAX,
    num_samples=None,
    num_iterations=None,
    temperature=None,
    noise_sigma=None,
    gamma=0.0,
    seed=0,
    device="cpu",
    save_path=None,
    max_steps=None,
    num_laps=1,
    show_progress=False,
    reference_mode="time_scroll",
    reference_search_window=80,
):
    ref_manager = ReferenceManager(ref_path, dt=control_dt, num_laps=num_laps)
    controller = BaselineMPPIController(
        dt=control_dt,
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
        gamma=gamma,
        seed=seed,
        device=device,
    )

    x = get_default_initial_state(ref_manager)
    ref_index = 0
    ref_index, _, _, x_ref_init, _ = _get_reference_bundle(
        ref_manager, 0, x, horizon, reference_mode, ref_index, reference_search_window
    )
    x_log = [x.copy()]
    x_ref_log = [x_ref_init]
    ref_index_log = [ref_index]
    u_log = []
    err_log = []
    status_log = []
    solve_times = []

    sim_steps = len(ref_manager) - 1 if max_steps is None else min(int(max_steps), len(ref_manager) - 1)
    for k in _step_iterator(sim_steps, "baseline_mppi", show_progress):
        ref_index, x_ref_window, u_ref_window, _, x_ref_next = _get_reference_bundle(
            ref_manager, k, x, horizon, reference_mode, ref_index, reference_search_window
        )
        sol = controller.solve(x, x_ref_window, u_ref_window)

        u = np.clip(sol["u0"], u_min, u_max)
        x = ss_disc_sincos_nhr(x, u, control_dt)

        x_log.append(x.copy())
        x_ref_log.append(x_ref_next)
        ref_index_log.append(ref_index)
        u_log.append(u.copy())
        err_log.append(x[:2] - x_ref_next[:2])
        status_log.append(sol["status"])
        solve_times.append(sol["solve_time"])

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
    acados_nlp_solver_type="SQP",
    use_reference_input=False,
    show_progress=False,
    reference_mode="time_scroll",
    reference_search_window=80,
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
        nlp_solver_type=acados_nlp_solver_type,
    )

    history_steps = predictor.config["history_steps"]
    x = get_default_initial_state(ref_manager)
    state_log = [x.copy()]
    input_log = []

    ref_index = 0
    ref_index, _, _, x_ref_init, _ = _get_reference_bundle(
        ref_manager, 0, x, horizon, reference_mode, ref_index, reference_search_window
    )
    x_log = [x.copy()]
    x_ref_log = [x_ref_init]
    ref_index_log = [ref_index]
    u_log = []
    err_log = []
    status_log = []
    solve_times = []

    sim_steps = len(ref_manager) - 1 if max_steps is None else min(int(max_steps), len(ref_manager) - 1)
    for k in _step_iterator(sim_steps, "history_mlp_acados", show_progress):
        z0 = build_history_augmented_state(state_log, input_log, history_steps, u_dim=2)
        ref_index, x_ref_window, u_ref_window, _, x_ref_next = _get_reference_bundle(
            ref_manager, k, x, horizon, reference_mode, ref_index, reference_search_window
        )
        u_cost_window = _input_target_window(u_ref_window, use_reference_input)
        sol = controller.solve(z0, x_ref_window, u_cost_window)

        u = np.clip(sol["u0"], u_min, u_max)
        x = ss_disc_sincos_nhr(x, u, control_dt)

        state_log.append(x.copy())
        input_log.append(u.copy())
        x_log.append(x.copy())
        x_ref_log.append(x_ref_next)
        ref_index_log.append(ref_index)
        u_log.append(u.copy())
        err_log.append(x[:2] - x_ref_next[:2])
        status_log.append(sol["status"])
        solve_times.append(sol["solve_time"])

    result = {
        "name": "history_mlp_acados",
        "x_log": np.asarray(x_log),
        "x_ref_log": np.asarray(x_ref_log),
        "ref_index_log": np.asarray(ref_index_log),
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
    acados_nlp_solver_type="SQP",
    use_reference_input=False,
    show_progress=False,
    reference_mode="time_scroll",
    reference_search_window=80,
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
        nlp_solver_type=acados_nlp_solver_type,
    )

    x = get_default_initial_state(ref_manager)
    state_log = [x.copy()]
    input_log = []

    ref_index = 0
    ref_index, _, _, x_ref_init, _ = _get_reference_bundle(
        ref_manager, 0, x, horizon, reference_mode, ref_index, reference_search_window
    )
    x_log = [x.copy()]
    x_ref_log = [x_ref_init]
    ref_index_log = [ref_index]
    u_log = []
    err_log = []
    status_log = []
    solve_times = []

    sim_steps = len(ref_manager) - 1 if max_steps is None else min(int(max_steps), len(ref_manager) - 1)
    for k in _step_iterator(sim_steps, "lstm_acados", show_progress):
        z0 = build_lstm_augmented_state(state_log, input_log, predictor)
        ref_index, x_ref_window, u_ref_window, _, x_ref_next = _get_reference_bundle(
            ref_manager, k, x, horizon, reference_mode, ref_index, reference_search_window
        )
        u_cost_window = _input_target_window(u_ref_window, use_reference_input)
        sol = controller.solve(z0, x_ref_window, u_cost_window)

        u = np.clip(sol["u0"], u_min, u_max)
        x = ss_disc_sincos_nhr(x, u, control_dt)

        state_log.append(x.copy())
        input_log.append(u.copy())
        x_log.append(x.copy())
        x_ref_log.append(x_ref_next)
        ref_index_log.append(ref_index)
        u_log.append(u.copy())
        err_log.append(x[:2] - x_ref_next[:2])
        status_log.append(sol["status"])
        solve_times.append(sol["solve_time"])

    result = {
        "name": "lstm_acados",
        "x_log": np.asarray(x_log),
        "x_ref_log": np.asarray(x_ref_log),
        "ref_index_log": np.asarray(ref_index_log),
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
    num_samples=None,
    num_iterations=None,
    temperature=None,
    noise_sigma=None,
    gamma=0.0,
    seed=0,
    device="cpu",
    save_path=None,
    max_steps=None,
    num_laps=1,
    show_progress=False,
    reference_mode="time_scroll",
    reference_search_window=80,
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
        gamma=gamma,
        seed=seed,
        device=device,
    )

    history_steps = controller.predictor.config["history_steps"]
    x = get_default_initial_state(ref_manager)
    state_log = [x.copy()]
    input_log = []

    ref_index = 0
    ref_index, _, _, x_ref_init, _ = _get_reference_bundle(
        ref_manager, 0, x, horizon, reference_mode, ref_index, reference_search_window
    )
    x_log = [x.copy()]
    x_ref_log = [x_ref_init]
    ref_index_log = [ref_index]
    u_log = []
    err_log = []
    status_log = []
    solve_times = []

    sim_steps = len(ref_manager) - 1 if max_steps is None else min(int(max_steps), len(ref_manager) - 1)
    for k in _step_iterator(sim_steps, "history_mlp_mppi", show_progress):
        x_hist, u_hist = extract_history_sequences(state_log, input_log, history_steps, u_dim=2)
        ref_index, x_ref_window, u_ref_window, _, x_ref_next = _get_reference_bundle(
            ref_manager, k, x, horizon, reference_mode, ref_index, reference_search_window
        )
        sol = controller.solve(x_hist, u_hist, x_ref_window, u_ref_window)

        u = np.clip(sol["u0"], u_min, u_max)
        x = ss_disc_sincos_nhr(x, u, control_dt)

        state_log.append(x.copy())
        input_log.append(u.copy())
        x_log.append(x.copy())
        x_ref_log.append(x_ref_next)
        ref_index_log.append(ref_index)
        u_log.append(u.copy())
        err_log.append(x[:2] - x_ref_next[:2])
        status_log.append(sol["status"])
        solve_times.append(sol["solve_time"])

    result = {
        "name": "history_mlp_mppi",
        "x_log": np.asarray(x_log),
        "x_ref_log": np.asarray(x_ref_log),
        "ref_index_log": np.asarray(ref_index_log),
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
    num_samples=None,
    num_iterations=None,
    temperature=None,
    noise_sigma=None,
    gamma=0.0,
    seed=0,
    device="cpu",
    save_path=None,
    max_steps=None,
    num_laps=1,
    show_progress=False,
    reference_mode="time_scroll",
    reference_search_window=80,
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
        gamma=gamma,
        seed=seed,
        device=device,
    )

    x = get_default_initial_state(ref_manager)
    state_log = [x.copy()]
    input_log = []

    ref_index = 0
    ref_index, _, _, x_ref_init, _ = _get_reference_bundle(
        ref_manager, 0, x, horizon, reference_mode, ref_index, reference_search_window
    )
    x_log = [x.copy()]
    x_ref_log = [x_ref_init]
    ref_index_log = [ref_index]
    u_log = []
    err_log = []
    status_log = []
    solve_times = []

    warmup_steps = controller.predictor.config["warmup_steps"]
    hidden_dim = controller.predictor.config["hidden_dim"]

    sim_steps = len(ref_manager) - 1 if max_steps is None else min(int(max_steps), len(ref_manager) - 1)
    for k in _step_iterator(sim_steps, "lstm_mppi", show_progress):
        x_curr = np.asarray(state_log[-1], dtype=np.float32)
        x_warm, u_warm = extract_lstm_warmup_sequences(state_log, input_log, warmup_steps, u_dim=2)
        if warmup_steps > 0:
            h0, c0 = controller.predictor.warmup(x_warm, u_warm)
        else:
            h0 = np.zeros(hidden_dim, dtype=np.float32)
            c0 = np.zeros(hidden_dim, dtype=np.float32)

        ref_index, x_ref_window, u_ref_window, _, x_ref_next = _get_reference_bundle(
            ref_manager, k, x, horizon, reference_mode, ref_index, reference_search_window
        )
        sol = controller.solve(x_curr, h0, c0, x_ref_window, u_ref_window)

        u = np.clip(sol["u0"], u_min, u_max)
        x = ss_disc_sincos_nhr(x, u, control_dt)

        state_log.append(x.copy())
        input_log.append(u.copy())
        x_log.append(x.copy())
        x_ref_log.append(x_ref_next)
        ref_index_log.append(ref_index)
        u_log.append(u.copy())
        err_log.append(x[:2] - x_ref_next[:2])
        status_log.append(sol["status"])
        solve_times.append(sol["solve_time"])

    result = {
        "name": "lstm_mppi",
        "x_log": np.asarray(x_log),
        "x_ref_log": np.asarray(x_ref_log),
        "ref_index_log": np.asarray(ref_index_log),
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


def run_transformer_mppi_sim(
    checkpoint_path="./checkpoints/transformer_model.pth",
    ref_path="./track_data/track_data.csv", control_dt=0.05, horizon=20,
    Q=DEFAULT_Q, R=DEFAULT_R, Qf=DEFAULT_QF, u_min=DEFAULT_U_MIN, u_max=DEFAULT_U_MAX,
    num_samples=None, num_iterations=None, temperature=None, noise_sigma=None,
    gamma=0.0, seed=0, device="cpu", save_path=None, max_steps=None, num_laps=1,
    show_progress=False, reference_mode="time_scroll", reference_search_window=80,
):
    ref_manager = ReferenceManager(ref_path, dt=control_dt, num_laps=num_laps)
    controller = TransformerMPPIController(
        checkpoint_path=checkpoint_path, horizon=horizon, Q=Q, R=R, Qf=Qf,
        u_min=u_min, u_max=u_max, num_samples=num_samples, num_iterations=num_iterations,
        temperature=temperature, noise_sigma=noise_sigma, gamma=gamma, seed=seed, device=device,
    )
    history_steps = controller.predictor.config["history_steps"]
    x = get_default_initial_state(ref_manager); state_log=[x.copy()]; input_log=[]
    ref_index=0; ref_index,_,_,x_ref_init,_=_get_reference_bundle(ref_manager,0,x,horizon,reference_mode,ref_index,reference_search_window)
    x_log=[x.copy()]; x_ref_log=[x_ref_init]; ref_index_log=[ref_index]; u_log=[]; err_log=[]; status_log=[]; solve_times=[]
    sim_steps=len(ref_manager)-1 if max_steps is None else min(int(max_steps),len(ref_manager)-1)
    for k in _step_iterator(sim_steps,"transformer_mppi",show_progress):
        x_hist,u_hist=extract_history_sequences(state_log,input_log,history_steps,u_dim=2)
        ref_index,x_ref_window,u_ref_window,_,x_ref_next=_get_reference_bundle(ref_manager,k,x,horizon,reference_mode,ref_index,reference_search_window)
        sol=controller.solve(x_hist,u_hist,x_ref_window,u_ref_window); u=np.clip(sol["u0"],u_min,u_max); x=ss_disc_sincos_nhr(x,u,control_dt)
        state_log.append(x.copy()); input_log.append(u.copy()); x_log.append(x.copy()); x_ref_log.append(x_ref_next); ref_index_log.append(ref_index); u_log.append(u.copy()); err_log.append(x[:2]-x_ref_next[:2]); status_log.append(sol["status"]); solve_times.append(sol["solve_time"])
    result={"name":"transformer_mppi","x_log":np.asarray(x_log),"x_ref_log":np.asarray(x_ref_log),"ref_index_log":np.asarray(ref_index_log),"u_log":np.asarray(u_log),"err_log":np.asarray(err_log),"status_log":np.asarray(status_log),"solve_times":np.asarray(solve_times)}
    result.update(summarize_closed_loop(result["x_log"],result["x_ref_log"],status_log,solve_times))
    if save_path is not None: os.makedirs(os.path.dirname(save_path),exist_ok=True); save_closed_loop_result(save_path,**result)
    return result
