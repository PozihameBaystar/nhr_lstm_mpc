import numpy as np
from tqdm import tqdm
from nhr_function import ss_disc_sincos_nhr, make_twist_from_jerk, make_twist_from_accel

if __name__ == "__main__":

    # Parameters
    dt = 0.05  # Time step
    accel_time_step = 4  # accel horizon time
    num_samples = 10  # Number of samples to generate

    # control input limits
    control_limit = np.array([2.0, 1.0])  # [v_max, omega_max]
    accel_limit = np.array([0.5, 0.5])  # [accel_v_max, accel_omega_max]

    # Generate dataset
    data_sincos = []

    for _ in tqdm(range(num_samples)):
        # Random initial state [x, y, c, s]
        x = np.random.uniform(-1, 1, size=4)
        theta = np.random.uniform(-np.pi, np.pi)
        x[2] = np.cos(theta)  # c
        x[3] = np.sin(theta)  # s
        
        time = 1000  # Total time for trajectory generation

        # Generate control input trajectory
        u_traj = make_twist_from_accel(time=time, control_time_step=dt, accel_time_step=accel_time_step,
                                        control_limit=control_limit, accel_limit=accel_limit)

        # Simulate trajectory using sinc/cos method
        for u in u_traj:
            x_next_sincos = ss_disc_sincos_nhr(x, u, dt)
            data_sincos.append(np.hstack((x, u, x_next_sincos)))
            x = x_next_sincos

    # Convert to numpy arrays
    data_sincos = np.array(data_sincos)

    # Save datasets to csv files
    np.savetxt("./data/nhr_sincos_dataset.csv", data_sincos, delimiter=",", header="x, y, c, s, v, omega, x_next, y_next, c_next, s_next", comments="")