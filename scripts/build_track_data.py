try:
    import scripts._bootstrap  # noqa: F401
except ModuleNotFoundError:
    import _bootstrap  # noqa: F401

import os

import matplotlib.pyplot as plt
import numpy as np

from nhr_lstm_mpc.reference.track_builder import TrackBuilder


def main():
    builder = TrackBuilder()
    (
        builder.add_straight(0.5)
        .add_curve(0.25, 180, turn_left=True)
        .add_straight(1.0)
        .add_curve(0.25, 180, turn_left=True)
        .add_straight(0.5)
    )

    print(f"Total Length: {builder.current_s:.2f} m")

    s_log, x_log, y_log, cos_log, sin_log, k_log = builder.get_numeric_arrays_sincos(ds=0.01)
    ref_points = np.column_stack((x_log, y_log, cos_log, sin_log))

    os.makedirs("./track_data", exist_ok=True)
    np.savetxt(
        "./track_data/track_data.csv",
        ref_points,
        delimiter=",",
        header="x, y, c, s",
        comments="",
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    ax1.plot(x_log, y_log, label="Reference Trajectory")
    ax1.set_aspect("equal")
    ax1.set_xlabel("Global X [m]")
    ax1.set_ylabel("Global Y [m]")
    ax1.set_title("Generated Trajectory")
    ax1.grid(True)
    ax1.legend()

    ax2.plot(s_log, k_log, "r-", label="Curvature")
    ax2.set_xlabel("Distance s [m]")
    ax2.set_ylabel("Curvature [1/m]")
    ax2.set_title("Curvature Profile")
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
