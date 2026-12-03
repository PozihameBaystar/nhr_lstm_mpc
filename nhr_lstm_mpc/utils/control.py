import numpy as np
import torch


def extract_history_sequences(state_log, input_log, history_steps, u_dim=2):
    history_steps = int(history_steps)
    u_dim = int(u_dim)
    if history_steps <= 0:
        raise ValueError("history_steps must be > 0")

    x_dim = len(state_log[0])
    pad_state = np.asarray(state_log[0], dtype=np.float64)
    pad_input = np.zeros(u_dim, dtype=np.float64)

    x_hist = []
    for idx in range(len(state_log) - history_steps, len(state_log)):
        if idx < 0:
            x_hist.append(pad_state.copy())
        else:
            x_hist.append(np.asarray(state_log[idx], dtype=np.float64).copy())

    u_hist = []
    history_u_steps = max(history_steps - 1, 0)
    for idx in range(len(input_log) - history_u_steps, len(input_log)):
        if idx < 0:
            u_hist.append(pad_input.copy())
        else:
            u_hist.append(np.asarray(input_log[idx], dtype=np.float64).copy())

    x_hist = np.asarray(x_hist, dtype=np.float32).reshape(history_steps, x_dim)
    u_hist = np.asarray(u_hist, dtype=np.float32).reshape(history_u_steps, u_dim)
    return x_hist, u_hist


def extract_lstm_warmup_sequences(state_log, input_log, warmup_steps, u_dim=2):
    warmup_steps = int(warmup_steps)
    u_dim = int(u_dim)
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be >= 0")

    x_dim = len(state_log[0])
    x_pad = np.asarray(state_log[0], dtype=np.float64)
    u_pad = np.zeros(u_dim, dtype=np.float64)

    x_warm = []
    u_warm = []
    start_idx = len(state_log) - 1 - warmup_steps

    for idx in range(start_idx, len(state_log) - 1):
        if idx < 0:
            x_warm.append(x_pad.copy())
            u_warm.append(u_pad.copy())
        else:
            x_warm.append(np.asarray(state_log[idx], dtype=np.float64).copy())
            u_warm.append(np.asarray(input_log[idx], dtype=np.float64).copy())

    x_warm = np.asarray(x_warm, dtype=np.float32).reshape(warmup_steps, x_dim)
    u_warm = np.asarray(u_warm, dtype=np.float32).reshape(warmup_steps, u_dim)
    return x_warm, u_warm


def build_history_augmented_state(state_log, input_log, history_steps, u_dim=2):
    x_hist, u_hist = extract_history_sequences(state_log, input_log, history_steps, u_dim=u_dim)
    history_u_steps = max(int(history_steps) - 1, 0)

    parts = [x_hist.reshape(-1)]
    if history_u_steps > 0:
        parts.append(u_hist.reshape(-1))
    return np.concatenate(parts, axis=0).astype(np.float64)


def compute_lstm_initial_state(state_log, input_log, predictor):
    """直近 warmup_steps の実測系列から (x_curr, h, c) を float32 で返す."""
    x_curr = np.asarray(state_log[-1], dtype=np.float32)
    warmup_steps = predictor.config["warmup_steps"]
    hidden_dim = predictor.config["hidden_dim"]
    x_warm, u_warm = extract_lstm_warmup_sequences(state_log, input_log, warmup_steps, u_dim=2)

    if warmup_steps > 0:
        h, c = predictor.warmup(x_warm, u_warm)
    else:
        h = np.zeros(hidden_dim, dtype=np.float32)
        c = np.zeros(hidden_dim, dtype=np.float32)
    return x_curr, h, c


def build_lstm_augmented_state(state_log, input_log, predictor):
    x_curr, h, c = compute_lstm_initial_state(state_log, input_log, predictor)
    return np.concatenate((x_curr.astype(np.float64), h.astype(np.float64), c.astype(np.float64)), axis=0)


def summarize_closed_loop(x_log, x_ref_log, status_log, solve_times):
    x_log = np.asarray(x_log, dtype=np.float64)
    x_ref_log = np.asarray(x_ref_log, dtype=np.float64)
    solve_times = np.asarray(solve_times, dtype=np.float64)

    rmse_xy = float(np.sqrt(np.mean(np.sum((x_log[:, :2] - x_ref_log[:, :2]) ** 2, axis=1))))
    success_ratio = float(np.mean(np.asarray([status == "success" for status in status_log], dtype=np.float64)))
    mean_solve_time = float(np.mean(solve_times)) if len(solve_times) > 0 else 0.0
    return {
        "rmse_xy": rmse_xy,
        "success_ratio": success_ratio,
        "mean_solve_time": mean_solve_time,
    }


def save_closed_loop_result(path, **arrays):
    np.savez(path, **arrays)
