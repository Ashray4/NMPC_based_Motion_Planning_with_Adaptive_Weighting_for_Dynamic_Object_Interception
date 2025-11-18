import casadi as ca
import optas
import spatial_casadi as sc
from os import system
import inspect
import os
import sys
import threading


def generate_new_solver(
    compileme=False, prediction_horizon=1, dt=0.1, end_cost=True, joint_state=False, adaptive_end_cost = False
):
    script_directory = os.path.dirname(
        os.path.abspath(inspect.getfile(inspect.currentframe()))
    )

    urdf_filename = script_directory + "/util/urdf/franka_fr3.urdf"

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

    # Define the MPC problem

    # weights for MPC
    Q_pos = 0.9
    Q_orient = 1
    Q_vel = 0.001

    R_in = 0.001

    # State: Joint Positions and Velocities
    nx = 28

    states = ca.SX.sym("states", nx)

    st_p = states[0:14]  # first 7 for left robot
    st_vel = states[14:28]

    # Control: joint accelerations for both robots
    nu = 14
    inputs = ca.SX.sym("inputs", nu)

    # matrix containing all states over all time steps +1 (each column is a state vector)
    Q = ca.SX.sym("Q", nx, prediction_horizon + 1)
    # matrix containing all the object positions over time
    nobj = 13

    # matrix containing all control actions over all time steps (each column is an action vector)
    U = ca.SX.sym("U", nu, prediction_horizon)
    # coloumn vector for storing initial state and target state(position only considered)

    # parameters for the nlp
    P = ca.SX.sym("P", nobj + nx)  # P = 37
    P_ref_x_vel = P[7:13]
    P_st_init = P[13:]

    # state update function
    # check here
    q_k_1 = st_p + st_vel * dt + 0.5 * inputs * (dt * dt)
    q_dot_k_1 = st_vel + inputs * dt
    RHS = ca.vertcat(ca.horzcat(q_k_1), ca.horzcat(q_dot_k_1))
    state_update_f = ca.Function("state_update_f", [states, inputs], [RHS])

    # forward kinematics mapping

    f_kin_l = franka_left.get_global_link_transform_function(tip)
    f_kin_r = franka_right.get_global_link_transform_function(tip)

    # Create a CasADi function to compute the Jacobian
    jacobian_function_l = franka_left.get_global_link_geometric_jacobian_function(
        tip, 1
    )
    jacobian_function_r = franka_right.get_global_link_geometric_jacobian_function(
        tip, 1
    )

    # incorparate P to involve cooperative constraints
    g = ca.vertcat(
        Q[:, 0] - P_st_init,  # Initial Contraint on state update equation
    )

    h = 0.2
    cost_fn = 0
    # update object transformation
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

    for k in range(prediction_horizon):
        st = Q[:, k]
        con = U[:, k]

        fk__l = f_kin_l(st[0:7])
        fk__r = f_kin_r(st[7:14])

        # end effector poses
        fk_P_l = fk__l[:3, 3]
        fk_P_r = fk__r[:3, 3]

        # end effector rotation matrices
        fk__R_l = fk__l[:3, :3]
        fk__R_r = fk__r[:3, :3]

        J__L = jacobian_function_l(st[0:7])
        J__R = jacobian_function_r(st[7:14])

        v__l = ca.mtimes(J__L, st[14:21])
        v__r = ca.mtimes(J__R, st[21:28])

        # Transform end-effector to the object frame
        right_ee_object_frame = ca.mtimes(fk__r, obj_trans_r)
        left_ee_object_frame = ca.mtimes(fk__l, obj_trans_l)

        eef_quat = sc.Rotation(
            sc.Rotation.from_matrix(left_ee_object_frame[:3, :3]).as_quat()
        ).as_quat()
        eef_target_quat = sc.Rotation(P[3:7]).as_quat()

        # mult = ca.dot(eef_quat, eef_target_quat)
        # mult = ca.if_else(ca.is_equal(eef_target_quat, eef_quat, 4), 1e-1, mult)
        # eef_theta = 2 * ca.acos(mult)

        # Calculate the relative rotation quaternion: q_diff = current * conjugate(target)
        # For unit quaternions, conjugate = [w, -x, -y, -z]
        target_conjugate = ca.vertcat(
            eef_target_quat[0],
            -eef_target_quat[1],
            -eef_target_quat[2],
            -eef_target_quat[3],
        )

        # Quaternion multiplication: q_diff = current ⊗ target_conjugate
        w1, x1, y1, z1 = eef_quat[0], eef_quat[1], eef_quat[2], eef_quat[3]
        w2, x2, y2, z2 = (
            target_conjugate[0],
            target_conjugate[1],
            target_conjugate[2],
            target_conjugate[3],
        )

        q_diff_w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        q_diff_x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        q_diff_y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        q_diff_z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

        quat_diff = ca.vertcat(q_diff_w, q_diff_x, q_diff_y, q_diff_z)
        # Convert relative quaternion to rotation vector
        angle = 2 * ca.atan2(ca.sqrt(q_diff_x**2 + q_diff_y**2 + q_diff_z**2), q_diff_w)

        # Handle small angles to avoid division by zero
        small_angle_threshold = 1e-6
        axis_norm = ca.sqrt(q_diff_x**2 + q_diff_y**2 + q_diff_z**2)
        scale = ca.if_else(
            axis_norm < small_angle_threshold,
            2 / (1 - (axis_norm**2) / 6),  # Taylor approximation
            angle / axis_norm,
        )

        rotvec = scale * ca.vertcat(q_diff_x, q_diff_y, q_diff_z)
        obj_orient_error = ca.norm_2(rotvec)  # Angular distance in radians
        # evaluation object properties
        obj_position = left_ee_object_frame[:3, 3]
        ob_vel = ((v__l) + (v__r)) / 2

        obj_pos_error = obj_position - P[0:3]  # reference position point
        # obj_orient_error = eef_theta
        obj_vel_error = ob_vel - P_ref_x_vel  # reference velocity

        

        if not end_cost and not adaptive_end_cost and not joint_state:
            cost_fn = (
                cost_fn
                + ca.sumsqr(obj_pos_error) * 4 
                + ca.sumsqr(obj_orient_error) * 6
                + ca.sumsqr(obj_vel_error) * Q_vel
            )
            #err_pos = ca.norm_2(obj_position    - P[0:3])
            #err_ori = ca.norm_2(eef_target_quat - eef_quat)

            cost_fn = cost_fn + ca.sumsqr(con) * 0.5 + ca.sumsqr(st[14:28]) * 0.4

        if adaptive_end_cost:
            # scalar error magnitudes
            err_pos = ca.norm_2(obj_position - P[0:3])
            err_ori = ca.norm_2(eef_target_quat - eef_quat)

            W_MAX_O = 1.0  # hard cap
            W_MAX_P = 2.0  # hard cap
            W_MIN_O = 0.1  # hard cap
            W_MIN_P = 0.1  # hard cap
            err_pos_max = 1.0   # max error where w_pos hits W_MAX
            err_ori_max = 1.0   # max error where w_ori hits W_MAX

            # Linear interpolation: 0 at err=0, W_MAX at err=err_max
            w_pos = W_MAX_P - (W_MAX_P - W_MIN_P) * ca.fmin(err_pos / err_pos_max, 1.0)
            w_ori = W_MAX_O - (W_MAX_O - W_MIN_O) * ca.fmin(err_ori / err_ori_max, 1.0)

            cost_fn = (
                cost_fn
                + ca.sumsqr(obj_pos_error) * w_pos
                + ca.sumsqr(obj_orient_error) * w_ori
            )

            cost_fn = cost_fn + ca.sumsqr(con) * R_in + ca.sumsqr(st[14:28]) * 0.04

        if end_cost:
             cost_fn = cost_fn + ca.sumsqr(con) * R_in + ca.sumsqr(st[14:28]) * 0.04

        if joint_state:
            home_pos = ca.DM(
                [
                    0,
                    -0.7853981633974483,
                    0,
                    -2.356194490192345,
                    0,
                    1.5707963267948966,
                    0.7853981633974483,
                    0,
                    -0.7853981633974483,
                    0,
                    -2.356194490192345,
                    0,
                    1.5707963267948966,
                    0.7853981633974483,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]
            )
            cost_fn = (
                cost_fn
                + ca.sumsqr(obj_pos_error) * Q_pos 
                + ca.sumsqr(obj_orient_error) * 0.5
                + ca.sumsqr(obj_vel_error) * Q_vel
            )
            cost_fn = cost_fn + ca.sumsqr(st - home_pos)
            cost_fn = cost_fn + ca.sumsqr(con) * 2*R_in + ca.sumsqr(st[14:28]) * 0.08

        elif k == prediction_horizon - 1:
         if adaptive_end_cost:
            err_pos = ca.norm_2(obj_position - P[0:3])
            err_ori = ca.norm_2(eef_target_quat - eef_quat)

            W_MAX_POS = 350.0   # value when error = 0
            W_MIN_POS = 100.0   # lower limit as error → err_max
            W_MAX_ORI = 10.0
            W_MIN_ORI = 2.0

            err_pos_max = 1.0   # define maximum expected position error
            err_ori_max = 1.0   # define maximum expected orientation error

            # Linear interpolation: clamp error to the maximum expected range
            w_pos = W_MAX_POS - (W_MAX_POS - W_MIN_POS) * ca.fmin(err_pos / err_pos_max, 1.0)
            w_ori = W_MAX_ORI - (W_MAX_ORI - W_MIN_ORI) * ca.fmin(err_ori / err_ori_max, 1.0)

            cost_fn += ca.sumsqr(obj_orient_error) * w_ori
            cost_fn += ca.sumsqr(obj_pos_error) * w_pos


         if end_cost:
             cost_fn += ca.sumsqr(obj_pos_error) * 500
             cost_fn += ca.sumsqr(obj_orient_error)*10

        st_next = Q[:, k + 1]

        st_next_Eul = state_update_f(st, con)

        # state update constraint
        g = ca.vertcat(g, st_next - st_next_Eul)

        grip_constraint = left_ee_object_frame[:3, 3] - right_ee_object_frame[:3, 3]
        g = ca.vertcat(g, grip_constraint[0])
        g = ca.vertcat(g, grip_constraint[1])
        g = ca.vertcat(g, grip_constraint[2])

        # orientation constraint in object frame
        orientation_constraint = (
            sc.Rotation.from_matrix(left_ee_object_frame[:3, :3]).as_quat()
            - sc.Rotation.from_matrix(right_ee_object_frame[:3, :3]).as_quat()
        )
        g = ca.vertcat(g, orientation_constraint)

    # print(cost_fn)
    OPT_variables = ca.vertcat(
        Q.reshape(
            (-1, 1)
        ),  # Example: 3x11 ---> 33x1 where 3=states, 11=prediction_horizon+1
        U.reshape((-1, 1)),
    )

    nlp_prob = {"f": cost_fn, "x": OPT_variables, "g": g, "p": P}

    opts = {
        "ipopt": {
            "max_iter": 100,
            "print_level": 0,
            "acceptable_tol": 1e-6,
            "acceptable_obj_change_tol": 1e-6,
            "linear_solver": "mumps",
        },
        "print_time": 1,
    }

    # input and forward kinematics constraints
    solver = ca.nlpsol("solver", "ipopt", nlp_prob, opts)

    if end_cost:
        name = "dual_mpc_solver_with_end"
    elif joint_state:
        name = "dual_mpc_joint_solver"
    else:
        name = "dual_mpc_solver"
    if compileme:
        solver.generate_dependencies(name + ".c")
        print("Compiling without optimization: ", name + ".so")
        system(
            "gcc -fPIC -shared "
            + name
            + ".c "
            + " -o "
            + script_directory
            + "/test_solvers/"
            + name
            + ".so"
        )
        os.remove(name + ".c")

    return solver


# compileMe = bool(sys.argv[1])
# predictionHorizon = int(sys.argv[2])
# generate_new_solver()
