import numpy as np
from nhr_lstm_mpc.utils.numeric import exact_div_float


def _to_rng(rng=None):
    if rng is None:
        return np.random.default_rng()
    return rng


def ss_disc_euler_nhr(
        x: np.ndarray,
        u: np.ndarray,
        dt: float,
) -> np.ndarray:
    """
    Discrete-time Nonholonomic Robot (NHR) state transition function using Euler integration.
    Args:
        x: State vector of shape (n,).
        u: Control input vector of shape (m,).
        dt: Time step for discrete integration.
    Returns:
        Next state vector of shape (n,).
    """
    # Extract state components
    x_pos, y_pos, theta = x
    v, omega = u

    # Compute next state using the discrete-time NHR equations
    x_next = x_pos + v * np.cos(theta) * dt
    y_next = y_pos + v * np.sin(theta) * dt
    theta_next = theta + omega * dt

    return np.array([x_next, y_next, theta_next])


def ss_disc_rk4_nhr(
        x: np.ndarray,
        u: np.ndarray,
        dt: float,
) -> np.ndarray:
    """
    Discrete-time Nonholonomic Robot (NHR) state transition function using Runge-Kutta 4th order (RK4) integration.
    Args:
        x: State vector of shape (n,).
        u: Control input vector of shape (m,).
        dt: Time step for discrete integration.
    Returns:
        Next state vector of shape (n,).
    """

    # Define the continuous-time dynamics
    def f(x, u):
        x_pos, y_pos, theta = x
        v, omega = u
        dx = v * np.cos(theta)
        dy = v * np.sin(theta)
        dtheta = omega
        return np.array([dx, dy, dtheta])

    # RK4 integration
    k1 = f(x, u)
    k2 = f(x + 0.5 * dt * k1, u)
    k3 = f(x + 0.5 * dt * k2, u)
    k4 = f(x + dt * k3, u)
    x_next = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    return x_next


def ss_disc_zoh_nhr(
        x: np.ndarray,
        u: np.ndarray,
        dt: float,
) -> np.ndarray:
    """
    Discrete-time Nonholonomic Robot (NHR) state transition function using Zero-Order Hold (ZOH).
    Args:
        x: State vector of shape (n,).
        u: Control input vector of shape (m,).
        dt: Time step for discrete integration.
    Returns:
        Next state vector of shape (n,).
    """
    # Extract state components
    x_pos, y_pos, theta = x
    v, omega = u

    # Compute next state using the discrete-time NHR equations with ZOH
    if abs(omega) >= 1e-2:
        x_next = x_pos + v / omega * (np.sin(theta + omega * dt) - np.sin(theta))
        y_next = y_pos - v / omega * (np.cos(theta + omega * dt) - np.cos(theta))
    else:
        x_next = x_pos + v * np.cos(theta) * dt
        y_next = y_pos + v * np.sin(theta) * dt
    theta_next = theta + omega * dt

    return np.array([x_next, y_next, theta_next])


def ss_disc_sincos_nhr(
        x: np.ndarray,
        u: np.ndarray,
        dt: float,
        eps: float = 1e-3,
) -> np.ndarray:
    """
    Discrete-time Nonholonomic Robot (NHR) state transition function using sinc and cosc functions.
    Args:
        x: State vector of shape (n,).
        u: Control input vector of shape (m,).
        dt: Time step for discrete integration.
    Returns:
        Next state vector of shape (n,).
    """
    x_pos, y_pos, c, s = x
    v, omega = u
    z = omega * dt

    sinc_z = np.sinc(z / np.pi)  # sin(z)/z
    if abs(z) < eps:
        cosc_z = 0.5 * z - (z**3) / 24.0  # (1-cos z)/z のテイラー近似
    else:
        cosc_z = (1.0 - np.cos(z)) / z

    x_next = x_pos + v * dt * (sinc_z * c - cosc_z * s)
    y_next = y_pos + v * dt * (sinc_z * s + cosc_z * c)

    cz, sz = np.cos(z), np.sin(z)
    c_next = c * cz - s * sz
    s_next = s * cz + c * sz

    return np.array([x_next, y_next, c_next, s_next])



def make_twist_from_jerk(
        time: float,
        control_time_step: float,
        control_limit: np.ndarray,
        jerk_limit: np.ndarray,
        rng=None,
) -> np.ndarray:
    """
    Generate a twist input for a nonholonomic robot given jerk limits.
    Args:
        time: Total time duration of the trajectory.
        control_time_step: Time step for control inputs.
        control_limit: Control input limits for the robot, shape (m,).
        jerk_limit: Jerk limits for the robot, shape (m,).
    Returns:
        Trajectory of control inputs, shape (N, m), where N is the number of time steps.
    """
    rng = _to_rng(rng)
    num_steps = exact_div_float(time, control_time_step)
    trajectory = np.zeros((num_steps, 2))

    # Generate jerk
    jerks = rng.uniform(-jerk_limit, jerk_limit, size=(num_steps, 2))

    # Generate control inputs based on jerk limits
    for i in range(num_steps):
        jerk = jerks[i]
        if i == 0:
            trajectory[i] = rng.uniform(-control_limit, control_limit, size=2)  # Initial control input
        else:
            trajectory[i] = trajectory[i-1] + 0.5 * jerk * control_time_step**2  # Update control input based on jerk
            trajectory[i] = np.clip(trajectory[i], -control_limit, control_limit)  # Ensure control limits are respected
    return trajectory


def make_twist_from_accel(
        time: float,
        control_time_step: float,
        accel_time_step: float,
        control_limit: np.ndarray,
        accel_limit: np.ndarray,
        rng=None,
) -> np.ndarray:
    """
    Generate a twist input for a nonholonomic robot given acceleration limits.
    Args:
        time: Total time duration of the trajectory.
        control_time_step: Time step for control inputs.
        accel_time_step: Time step for accel change.
        control_limit: Control input limits for the robot, shape (m,).
        accel_limit: Acceleration limits for the robot, shape (m,).
    Returns:
        Trajectory of control inputs, shape (N, m), where N is the number of time steps.
    """
    rng = _to_rng(rng)
    num_steps = exact_div_float(time, control_time_step)
    accel_horizon = exact_div_float(accel_time_step, control_time_step)
    accel_nums = exact_div_float(time, accel_time_step)
    trajectory = np.zeros((num_steps, 2))

    # Generate piecewise-constant acceleration profile.
    accels = []
    for _ in range(accel_nums):
        accel_block = rng.uniform(-accel_limit, accel_limit, size=2)
        accels.append(np.repeat(accel_block[None, :], accel_horizon, axis=0))
    accels = np.vstack(accels)

    # Generate control inputs based on acceleration limits
    for i in range(num_steps):
        accel = accels[i]
        if i == 0:
            trajectory[i] = rng.uniform(-control_limit, control_limit, size=2)  # Initial control input
        else:
            trajectory[i] = trajectory[i-1] + accel * control_time_step  # Update control input based on acceleration
            trajectory[i] = np.clip(trajectory[i], -control_limit, control_limit)  # Ensure control limits are respected
    return trajectory


def make_twist_balanced(
        num_steps: int,
        control_time_step: float,
        control_limit: np.ndarray,
        accel_limit: np.ndarray,
        switch_prob: float = 0.08,
        edge_prob: float = 0.35,
        edge_level_min: float = 0.7,
        filter_tau: float = 0.35,
        noise_std: np.ndarray | float = 0.02,
        rng=None,
) -> np.ndarray:
    """
    Generate a smooth but diverse control sequence for identification.

    The sequence is intentionally designed to:
    - cover interior and boundary regions of the control domain,
    - respect acceleration constraints,
    - avoid overly correlated random-walk-only excitation.
    """
    rng = _to_rng(rng)
    num_steps = int(num_steps)
    if num_steps <= 0:
        raise ValueError("num_steps must be > 0")

    control_limit = np.asarray(control_limit, dtype=np.float64).reshape(2)
    accel_limit = np.asarray(accel_limit, dtype=np.float64).reshape(2)
    noise_std = np.asarray(noise_std, dtype=np.float64)
    if noise_std.ndim == 0:
        noise_std = np.full(2, float(noise_std), dtype=np.float64)
    noise_std = np.broadcast_to(noise_std, (2,)).copy()

    switch_prob = float(np.clip(switch_prob, 0.0, 1.0))
    edge_prob = float(np.clip(edge_prob, 0.0, 1.0))
    edge_level_min = float(np.clip(edge_level_min, 0.0, 1.0))
    alpha = min(float(control_time_step / max(filter_tau, 1e-6)), 1.0)
    du_max = accel_limit * float(control_time_step)

    trajectory = np.zeros((num_steps, 2), dtype=np.float64)
    u_curr = rng.uniform(-control_limit, control_limit, size=2)
    u_target = u_curr.copy()

    for i in range(num_steps):
        if i == 0 or rng.random() < switch_prob:
            if rng.random() < edge_prob:
                sign = rng.choice(np.array([-1.0, 1.0]), size=2)
                scale = edge_level_min + (1.0 - edge_level_min) * rng.random(2)
                u_target = sign * scale * control_limit
            else:
                u_target = rng.uniform(-control_limit, control_limit, size=2)

        u_des = (1.0 - alpha) * u_curr + alpha * u_target
        if np.any(noise_std > 0.0):
            u_des = u_des + rng.normal(0.0, noise_std, size=2)

        du = np.clip(u_des - u_curr, -du_max, du_max)
        u_curr = np.clip(u_curr + du, -control_limit, control_limit)
        trajectory[i] = u_curr

    return trajectory
