import numpy as np
from utils import exact_div_float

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
    if omega >= 1e-2:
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
    num_steps = int(time / control_time_step)
    trajectory = np.zeros((num_steps, 2))

    # Generate jerk
    jerks = np.random.uniform(-jerk_limit, jerk_limit, size=(num_steps, 2))

    # Generate control inputs based on jerk limits
    for i in range(num_steps):
        jerk = jerks[i]
        if i == 0:
            trajectory[i] = np.random.uniform(-control_limit, control_limit,size=2)  # Initial control input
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
    num_steps = exact_div_float(time, control_time_step)
    accel_horizon = exact_div_float(accel_time_step, control_time_step)
    accel_nums = exact_div_float(time, accel_time_step)
    trajectory = np.zeros((num_steps, 2))

    # Generate acceleration
    accels = []
    for i in range(accel_nums):
        accels.append(np.random.uniform(-accel_limit, accel_limit, size=(accel_horizon, 2)))
    accels = np.vstack(accels)

    # Generate control inputs based on acceleration limits
    for i in range(num_steps):
        accel = accels[i]
        if i == 0:
            trajectory[i] = np.random.uniform(-control_limit, control_limit,size=2)  # Initial control input
        else:
            trajectory[i] = trajectory[i-1] + accel * control_time_step  # Update control input based on acceleration
            trajectory[i] = np.clip(trajectory[i], -control_limit, control_limit)  # Ensure control limits are respected
    return trajectory