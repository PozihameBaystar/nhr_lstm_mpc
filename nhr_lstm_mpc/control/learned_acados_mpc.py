import os
import time

import casadi as ca
import l4casadi
import numpy as np
import torch
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver


def _get_current_state_slice(wrapper):
    x_dim = int(getattr(wrapper, "x_dim", 4))
    start = int(getattr(wrapper, "current_state_start", 0))
    end = int(getattr(wrapper, "current_state_end", start + x_dim))

    if end - start != x_dim:
        raise ValueError(
            "Invalid current state slice in wrapper: "
            f"start={start}, end={end}, x_dim={x_dim}"
        )
    return start, end, x_dim


def export_learned_discrete_model(wrapper, name, build_dir):
    model = AcadosModel()
    model.name = name

    x = ca.MX.sym("x", wrapper.z_dim, 1)
    u = ca.MX.sym("u", wrapper.u_dim, 1)

    xu_row = ca.hcat([x.T, u.T])
    l4c_model = l4casadi.L4CasADi(
        wrapper,
        batched=True,
        device="cpu",
        name=f"{name}_l4c",
        build_dir=build_dir,
    )
    x_next = l4c_model(xu_row).T

    state_start, state_end, x_dim = _get_current_state_slice(wrapper)
    x_curr = x[state_start:state_end]

    _verify_l4casadi_jacobian(wrapper, x, u, x_next)

    model.x = x
    model.u = u
    model.disc_dyn_expr = x_next
    model.cost_y_expr = ca.vertcat(x_curr, u)
    model.cost_y_expr_e = x_curr
    model.dyn_ext_fun_type = "casadi"
    return model, l4c_model, x_dim


def _verify_l4casadi_jacobian(wrapper, x, u, x_next, num_points=2, seed=0, rtol=1e-3):
    """
    L4CasADi が生成したヤコビアンを torch autograd と突き合わせる.

    L4CasADi は model をトレースしてヤコビアンを作るため, model 内の in-place 演算などで
    forward 値は正しいままヤコビアンだけが壊れることがある. その場合 acados は誤った勾配で
    最適化して破綻するので, ソルバ生成前にここで検出する.
    """
    jac_fn = ca.Function("l4c_jac_check", [x, u], [ca.jacobian(x_next, ca.vertcat(x, u))])
    generator = torch.Generator().manual_seed(seed)
    for _ in range(num_points):
        xu = 0.3 * torch.randn(1, wrapper.z_dim + wrapper.u_dim, generator=generator)
        z_np = xu[0, :wrapper.z_dim].double().numpy()
        u_np = xu[0, wrapper.z_dim:].double().numpy()
        jac_l4c = np.asarray(jac_fn(z_np, u_np))
        jac_torch = torch.autograd.functional.jacobian(lambda a: wrapper(a)[0], xu)[:, 0, :].double().numpy()

        err = float(np.max(np.abs(jac_l4c - jac_torch)))
        tol = rtol * max(1.0, float(np.max(np.abs(jac_torch))))
        if not np.isfinite(err) or err > tol:
            raise RuntimeError(
                f"L4CasADi Jacobian mismatch for {type(wrapper).__name__}: "
                f"max|J_l4casadi - J_torch| = {err:.3e} > {tol:.3e}. "
                "model 内の in-place 演算 (x[..., i] = ...) が L4CasADi のトレースを壊していないか確認してください."
            )


class AcadosLearnedMPC:
    def __init__(
        self,
        wrapper,
        dt,
        horizon,
        Q,
        R,
        Qf,
        u_min,
        u_max,
        code_export_directory,
        nlp_solver_type="SQP",
    ):
        self.wrapper = wrapper
        self.dt = float(dt)
        self.horizon = int(horizon)
        self.nx = wrapper.z_dim
        self.nu = wrapper.u_dim
        self.u_min = np.asarray(u_min, dtype=np.float64)
        self.u_max = np.asarray(u_max, dtype=np.float64)

        model, l4c_model, x_cost_dim = export_learned_discrete_model(
            wrapper=wrapper,
            name=os.path.basename(code_export_directory),
            build_dir=code_export_directory,
        )
        self.l4c_model = l4c_model
        self.x_cost_dim = x_cost_dim
        self.ny = self.x_cost_dim + self.nu

        ocp = AcadosOcp()
        ocp.model = model
        ocp.code_export_directory = code_export_directory
        ocp.solver_options.N_horizon = self.horizon

        ocp.cost.cost_type = "NONLINEAR_LS"
        ocp.cost.cost_type_e = "NONLINEAR_LS"
        ocp.cost.W = np.block(
            [
                [Q, np.zeros((self.x_cost_dim, self.nu))],
                [np.zeros((self.nu, self.x_cost_dim)), R],
            ]
        )
        ocp.cost.W_e = Qf
        ocp.cost.yref = np.zeros(self.ny)
        ocp.cost.yref_e = np.zeros(self.x_cost_dim)

        ocp.constraints.lbu = self.u_min
        ocp.constraints.ubu = self.u_max
        ocp.constraints.idxbu = np.arange(self.nu)
        ocp.constraints.x0 = np.zeros(self.nx)

        ocp.solver_options.tf = self.horizon * self.dt
        ocp.solver_options.integrator_type = "DISCRETE"
        ocp.solver_options.nlp_solver_type = nlp_solver_type
        ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
        ocp.solver_options.print_level = 0
        # NN のヤコビアンは条件数が大きくなりやすい。
        # LM 正則化でヘッセ近似を安定させ、QP の max_iter も増やす。
        ocp.solver_options.levenberg_marquardt = 1e-4
        ocp.solver_options.qp_solver_iter_max = 200
        ocp.solver_options.model_external_shared_lib_dir = l4c_model.shared_lib_dir
        ocp.solver_options.model_external_shared_lib_name = l4c_model.name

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

    def _warm_start(self, z0, x_ref_window, u_ref_window):
        if self.last_x is None or self.last_u is None:
            for k in range(self.horizon + 1):
                self.solver.set(k, "x", np.tile(z0.reshape(-1), 1))
            for k in range(self.horizon):
                self.solver.set(k, "u", u_ref_window[k])
            return

        for k in range(self.horizon - 1):
            self.solver.set(k, "x", self.last_x[k + 1])
            self.solver.set(k, "u", self.last_u[k + 1])
        self.solver.set(self.horizon - 1, "u", self.last_u[-1])
        self.solver.set(self.horizon, "x", self.last_x[-1])
        self.solver.set(0, "x", z0)

    def solve(self, z0, x_ref_window, u_ref_window):
        z0 = np.asarray(z0, dtype=np.float64).reshape(-1)
        x_ref_window = np.asarray(x_ref_window, dtype=np.float64)
        u_ref_window = np.asarray(u_ref_window, dtype=np.float64)

        self.solver.set(0, "lbx", z0)
        self.solver.set(0, "ubx", z0)
        self._set_stage_refs(x_ref_window, u_ref_window)
        self._warm_start(z0, x_ref_window, u_ref_window)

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
