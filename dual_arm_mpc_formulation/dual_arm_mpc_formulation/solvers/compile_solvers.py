import sys
import os

from enum import Enum


class MPCSolvers(Enum):
    DUAL_MPC_WITHOUT_END = 1
    DUAL_MPC_WITH_END = 2
    JOINT_STATE = 3


def compile_solvers(mpc_solver=MPCSolvers.JOINT_STATE, prediction_horizon=3, all=True):
    sys.path.append(
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    )
    if mpc_solver == MPCSolvers.JOINT_STATE or all:
        from dual_arm_mpc_formulation.solvers.casadi_solver.dual_mpc_solver import (
            generate_new_solver,
        )

        generate_new_solver(
            compileme=True,
            prediction_horizon=prediction_horizon,
            end_cost=False,
            joint_state=True,
        )
    if mpc_solver == MPCSolvers.DUAL_MPC_WITH_END or all:
        from dual_arm_mpc_formulation.solvers.casadi_solver.dual_mpc_solver import (
            generate_new_solver,
        )

        generate_new_solver(
            compileme=True, prediction_horizon=prediction_horizon, end_cost=True,joint_state=False
        )
    if mpc_solver == MPCSolvers.DUAL_MPC_WITHOUT_END or all:
        from dual_arm_mpc_formulation.solvers.casadi_solver.dual_mpc_solver import (
            generate_new_solver,
        )

        generate_new_solver(
            compileme=True, prediction_horizon=prediction_horizon, end_cost=False,joint_state=False
        )


#compile_solvers()
