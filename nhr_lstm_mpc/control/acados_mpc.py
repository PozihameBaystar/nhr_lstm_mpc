import time

import numpy as np
import casadi
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver


def export_nhr_sincos_model():
    model = AcadosModel()
    model.name = "nhr_sincos_mpc"

    x = casadi.SX.sym("x")
    y = casadi.SX.sym("y")
    c = casadi.SX.sym("c")
    s = casadi.SX.sym("s")
    states = casadi.vertcat(x, y, c, s)

    v = casadi.SX.sym("v")
    omega = casadi.SX.sym("omega")
    controls = casadi.vertcat(v, omega)
    xdot = casadi.SX.sym("xdot", 4)

    f_expl = casadi.vertcat(
        v * c,
        v * s,
        -omega * s,
        omega * c,
    )

    model.x = states
    model.u = controls
    model.xdot = xdot
    model.f_expl_expr = f_expl
    model.f_impl_expr = xdot - f_expl
    model.cost_y_expr = casadi.vertcat(states, controls)
    model.cost_y_expr_e = states
    return model


class AcadosNHRMPC:
    def __init__(
        self,
        dt,
        horizon,
        Q,
        R,
        Qf,
        u_min,
        u_max,
        code_export_directory="acados_generated/nhr_sincos_mpc",
        nlp_solver_type="SQP",
    ):
        self.dt = float(dt)
        self.horizon = int(horizon)
        self.nx = 4
        self.nu = 2
        self.ny = self.nx + self.nu
        self.code_export_directory = code_export_directory

        model = export_nhr_sincos_model()
        ocp = AcadosOcp()
        ocp.model = model
        ocp.code_export_directory = code_export_directory
        ocp.solver_options.N_horizon = self.horizon

        ocp.cost.cost_type = "NONLINEAR_LS"
        ocp.cost.cost_type_e = "NONLINEAR_LS"
        ocp.cost.W = np.block(
            [
                [Q, np.zeros((self.nx, self.nu))],
                [np.zeros((self.nu, self.nx)), R],
            ]
        )
        ocp.cost.W_e = Qf
        ocp.cost.yref = np.zeros(self.ny)
        ocp.cost.yref_e = np.zeros(self.nx)

        ocp.constraints.lbu = np.asarray(u_min, dtype=np.float64)
        ocp.constraints.ubu = np.asarray(u_max, dtype=np.float64)
        ocp.constraints.idxbu = np.arange(self.nu)
        ocp.constraints.x0 = np.zeros(self.nx)

        ocp.solver_options.tf = self.horizon * self.dt
        ocp.solver_options.integrator_type = "ERK"
        ocp.solver_options.nlp_solver_type = nlp_solver_type
        ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
        ocp.solver_options.print_level = 0
        ocp.solver_options.levenberg_marquardt = 1e-4
        ocp.solver_options.qp_solver_iter_max = 200

        self.solver = AcadosOcpSolver(
            ocp,
            json_file=f"{code_export_directory}.json",
            verbose=False,
        )

        self.last_x = None
        self.last_u = None

    def _set_stage_refs(self, x_ref_window, u_ref_window):
        for k in range(self.horizon):
            yref = np.concatenate((x_ref_window[k], u_ref_window[k]))
            self.solver.set(k, "yref", yref)
        self.solver.set(self.horizon, "yref", x_ref_window[self.horizon])

    def _warm_start(self, x0, x_ref_window, u_ref_window):
        if self.last_x is None or self.last_u is None:
            for k in range(self.horizon):
                self.solver.set(k, "x", x_ref_window[k])
                self.solver.set(k, "u", u_ref_window[k])
            self.solver.set(self.horizon, "x", x_ref_window[self.horizon])
            return

        for k in range(self.horizon - 1):
            self.solver.set(k, "x", self.last_x[k + 1])
            self.solver.set(k, "u", self.last_u[k + 1])
        self.solver.set(self.horizon - 1, "u", self.last_u[-1])
        self.solver.set(self.horizon, "x", self.last_x[-1])
        self.solver.set(0, "x", x0)

    def solve(self, x0, x_ref_window, u_ref_window):
        x0 = np.asarray(x0, dtype=np.float64)
        x_ref_window = np.asarray(x_ref_window, dtype=np.float64)
        u_ref_window = np.asarray(u_ref_window, dtype=np.float64)

        self.solver.set(0, "lbx", x0)
        self.solver.set(0, "ubx", x0)
        self._set_stage_refs(x_ref_window, u_ref_window)
        self._warm_start(x0, x_ref_window, u_ref_window)

        tic = time.perf_counter()
        status = self.solver.solve()
        solve_time = time.perf_counter() - tic

        x_opt = np.vstack([self.solver.get(k, "x") for k in range(self.horizon + 1)])
        u_opt = np.vstack([self.solver.get(k, "u") for k in range(self.horizon)])

        self.last_x = x_opt.copy()
        self.last_u = u_opt.copy()

        return {
            "status": "success" if status == 0 else f"status_{status}",
            "u0": u_opt[0],
            "u_opt": u_opt,
            "x_opt": x_opt,
            "acados_status": int(status),
            "solve_time": solve_time,
        }
