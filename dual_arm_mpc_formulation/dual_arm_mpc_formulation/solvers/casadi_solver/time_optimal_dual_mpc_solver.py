import casadi as ca
import optas
import spatial_casadi as sc
from os import system
import inspect
import os


def generate_new_solver(compileme=False, prediction_horizon=1):
    script_directory = os.path.dirname(
        os.path.abspath(inspect.getfile(inspect.currentframe()))
    )

    urdf_filename = script_directory + "/util/urdf/franka_fr3.urdf"
    print(prediction_horizon)
    franka_left = optas.RobotModel(
        urdf_filename=urdf_filename, name="robot", time_derivs=[1]
    )
    franka_right = optas.RobotModel(
        urdf_filename=urdf_filename, name="robot", time_derivs=[1]
    )

    frankal_base_position = [0.0, -0.58, 0.0, 0, 0, 1.57]
    frankar_base_position = [0.0, 0.58, 0.0, 0, 0, -1.57]

    franka_left.add_base_frame(
        "global_world", frankal_base_position[:3], frankal_base_position[3:6]
    )
    franka_right.add_base_frame(
        "global_world", frankar_base_position[:3], frankar_base_position[3:6]
    )

    tip = "fr3_hand"
    dt = 0.1

    Q_pos = 0.5
    Q_orient = 1
    Q_vel = 0.1
    w_t1 = 0.8
    R_in = 0.01

    nx = 29
    states = ca.SX.sym("states", nx)
    st_p = states[0:14]
    st_vel = states[14:28]
    t_k = states[-1]

    nu = 15
    inputs = ca.SX.sym("inputs", nu)
    change_vel = inputs[0:14]
    delta_t_k = inputs[-1]

    Q = ca.SX.sym("Q", nx, prediction_horizon + 1)
    U = ca.SX.sym("U", nu, prediction_horizon)
    nobj = 13
    P = ca.SX.sym("P", nobj + nx)
    P_ref_x_vel = P[7:13]
    P_st_init = P[13:]

    acc_limits = ca.DM([15, 7.5, 10, 12.5, 15, 20, 20])
    acc_limits_14 = ca.vertcat(acc_limits, acc_limits)
    diag_matrix_acc_limits = ca.diag(acc_limits_14)
    acc_inv_limits = ca.inv(diag_matrix_acc_limits)

    q_k_1 = (
        st_p
        + (st_vel + change_vel) * delta_t_k
        - 0.5 * ca.mtimes(acc_inv_limits,(change_vel * ca.fabs(change_vel)))
    )
    q_dot_k_1 = st_vel + change_vel
    RHS = ca.vertcat(q_k_1, q_dot_k_1, t_k + delta_t_k)
    state_update_f = ca.Function("state_update_f", [states, inputs], [RHS])

    f_kin_l = franka_left.get_global_link_transform_function(tip)
    f_kin_r = franka_right.get_global_link_transform_function(tip)
    jacobian_function_l = franka_left.get_global_link_geometric_jacobian_function(
        tip, 1
    )
    jacobian_function_r = franka_right.get_global_link_geometric_jacobian_function(
        tip, 1
    )

    g = ca.vertcat(Q[:, 0] - P_st_init)
    h = 0.2
    cost_fn = 0

    obj_trans_l = ca.DM(
        [
            [0.000796327, 1, 0.0, 0.273109],
            [1, -0.000796327, 0.0, -0.00046187],
            [0.0, 0.0, -1, 0.0],
            [0.0, 0, 0.0, 1],
        ]
    )
    obj_trans_r = ca.DM(
        [
            [0.000796327, -1, 0.0, 0.273109],
            [-1, -0.000796327, 0.0, 0.000461869],
            [0.0, 0.0, -1, 0.0],
            [0, 0.0, 0.0, 1],
        ]
    )
    q_min = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973,-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
    q_max = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973, 2.8973,2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973, 2.8973]

    for k in range(prediction_horizon):
        st = Q[:, k]
        con = U[:, k]
        st_pos = st[0:14]
        st_velocity = st[14:28]
        con_u = con[0:14]
        con_delta_tk = con[-1]

        fk__l = f_kin_l(st[0:7])
        fk__r = f_kin_r(st[7:14])

        fk_P_l = fk__l[:3, 3]
        fk_P_r = fk__r[:3, 3]
        fk__R_l = fk__l[:3, :3]
        fk__R_r = fk__r[:3, :3]

        J__L = jacobian_function_l(st[0:7])
        J__R = jacobian_function_r(st[7:14])
        v__l = ca.mtimes(J__L, st[14:21])
        v__r = ca.mtimes(J__R, st[21:28])

        right_ee_object_frame = ca.mtimes(fk__r, obj_trans_r)
        left_ee_object_frame = ca.mtimes(fk__l, obj_trans_l)

        eef_quat = sc.Rotation(
            sc.Rotation.from_matrix(left_ee_object_frame).as_quat()
        ).as_quat()
        eef_target_quat = sc.Rotation(P[3:7]).as_quat()
        mult = sum([eef_quat[i] * eef_target_quat[i] for i in range(4)])
        eef_theta = 2 * ca.acos(mult)

        obj_position = left_ee_object_frame[:3, 3]
        ob_vel = (v__l + v__r) / 2

        obj_pos_error = obj_position - P[0:3]
        obj_orient_error = eef_theta
        obj_vel_error = ob_vel - P_ref_x_vel

        cost_fn += ca.sumsqr(con_u) * R_in + ca.sumsqr(con_delta_tk) * w_t1
        if k == prediction_horizon - 1:
            cost_fn += ca.sumsqr(obj_pos_error) * Q_pos
            cost_fn += ca.sumsqr(obj_orient_error) * Q_orient 
            cost_fn += ca.sumsqr(obj_vel_error) * Q_vel
            # g = ca.vertcat(g, ca.sumsqr(obj_pos_error), ca.sumsqr(obj_orient_error))

        st_next = Q[:, k + 1]
        st_next_Eul = state_update_f(st, con)
        g = ca.vertcat(g, st_next - st_next_Eul)

        grip_constraint = fk_P_l - fk_P_r
        g = ca.vertcat(g, grip_constraint)

        orientation_constraint = (
            sc.Rotation.from_matrix(fk__R_l).as_quat()
            - sc.Rotation.from_matrix(fk__R_r).as_quat()
        )
        g = ca.vertcat(g, orientation_constraint)

        # for i in range(nu - 1):
        #     g = ca.vertcat(g, ca.fabs(con_u[i]) - acc_limits_14[i] * con_delta_tk) #should be -infinity lower bound
        #     vel_i = st_velocity[i]
        #     dvel_i = con_u[i]
            # acc_i = acc_limits_14[i]
            # reversal_condition = vel_i * (vel_i + dvel_i)

            # q_i = st_pos[i]
            # q_hat = ca.if_else(
            #     vel_i > 0,
            #     q_i + (vel_i**2) / (2 * acc_i),
            #     q_i - (vel_i**2) / (2 * acc_i),
            # )

            # constraint_expr = ca.if_else(
            #     reversal_condition < 0,
            #     ca.vertcat(q_hat - q_max[i], q_min[i] - q_hat),
            #     ca.vertcat(0.0, 0.0),
            # )
            # g = ca.vertcat(g, constraint_expr)

    # print(g.size())
    OPT_variables = ca.vertcat(Q.reshape((-1, 1)), U.reshape((-1, 1)))
    nlp_prob = {"f": cost_fn, "x": OPT_variables, "g": g, "p": P}

    opts = {
        "ipopt": {
            "max_iter": 100,
            "print_level": 4,
            "acceptable_tol": 1e-6,
            "acceptable_obj_change_tol": 1e-6,
            "linear_solver": "mumps",
        },
        "print_time": 1,
    }

    solver = ca.nlpsol("solver", "ipopt", nlp_prob, opts)

    if compileme:
        solver.generate_dependencies("dual_time_optimal_mpc_solver.c")
        print("Compiling without optimization: ", "dual_time_optimal_mpc_solver.so")
        system(
            "gcc -fPIC -shared "
            + "dual_time_optimal_mpc_solver.c "
            + " -o "
            + script_directory
            + "/test_solvers/dual_time_optimal_mpc_solver.so"
        )
        os.remove("dual_time_optimal_mpc_solver.c")

    return solver


# Run the solver generation
generate_new_solver()
