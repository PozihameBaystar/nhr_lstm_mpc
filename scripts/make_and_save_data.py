try:
    import scripts._bootstrap  # noqa: F401
except ModuleNotFoundError:
    import _bootstrap  # noqa: F401

import numpy as np
from tqdm import tqdm
from nhr_lstm_mpc.dynamics.unicycle import ss_disc_euler_nhr, ss_disc_rk4_nhr, ss_disc_zoh_nhr, make_twist_from_jerk

if __name__ == "__main__":

    # Parameters
    dt = 0.05  # Time step
    num_samples = 10  # Number of samples to generate

    # control input limits
    control_limit = np.array([2.0, 1.0])  # [v_max, omega_max]
    jerk_limit = np.array([0.5, 0.5])  # [jerk_v_max, jerk_omega_max]

    # Generate dataset
    data_euler = []
    data_rk4 = []
    data_zoh = []

    for _ in tqdm(range(num_samples)):
        # Random initial state [x, y, theta]
        x = np.random.uniform(-5, 5, size=3)
        
        time = 1000  # Total time for trajectory generation

        # Generate control input trajectory
        u_traj = make_twist_from_jerk(time=time, control_time_step=dt, control_limit=control_limit, jerk_limit=jerk_limit)

        # Simulate trajectory using Euler method
        for u in u_traj:
            x_next_euler = ss_disc_euler_nhr(x, u, dt)
            data_euler.append(np.hstack((x, u, x_next_euler)))
            x = x_next_euler

        # Reset initial state for RK4 simulation
        x = np.random.uniform(-5, 5, size=3)

        # Simulate trajectory using RK4 method
        for u in u_traj:
            x_next_rk4 = ss_disc_rk4_nhr(x, u, dt)
            data_rk4.append(np.hstack((x, u, x_next_rk4)))
            x = x_next_rk4

        # Reset initial state for ZOH simulation
        x = np.random.uniform(-5, 5, size=3)

        # Simulate trajectory using ZOH method
        for u in u_traj:
            x_next_zoh = ss_disc_zoh_nhr(x, u, dt)
            data_zoh.append(np.hstack((x, u, x_next_zoh)))
            x = x_next_zoh

    # Convert to numpy arrays
    data_euler = np.array(data_euler)
    data_rk4 = np.array(data_rk4)
    data_zoh = np.array(data_zoh)

    # Save datasets to csv files
    np.savetxt("./data/nhr_euler_dataset.csv", data_euler, delimiter=",", header="x, y, theta, v, omega, x_next, y_next, theta_next", comments="")
    np.savetxt("./data/nhr_rk4_dataset.csv", data_rk4, delimiter=",", header="x, y, theta, v, omega, x_next, y_next, theta_next", comments="")
    np.savetxt("./data/nhr_zoh_dataset.csv", data_zoh, delimiter=",", header="x, y, theta, v, omega, x_next, y_next, theta_next", comments="")
