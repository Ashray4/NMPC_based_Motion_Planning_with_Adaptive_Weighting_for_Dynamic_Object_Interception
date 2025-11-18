# Simulation using Robotics Toolbox and Swift
import roboticstoolbox as rtb
import swift
import casadi as ca
import numpy as np
import urdf2casadi.urdfparser as u2c
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from time import time
import time as toyboy
from spatialmath import SE3
import optas
import spatial_casadi as sc
from os import system
import json
from ruckig import InputParameter, OutputParameter, Result, Ruckig
# Define the robots

# ca.DM_set_precision(2)
# ca.SX_set_precision(2)

def DM2Arr(dm):
    return np.array(dm.full())


def get_object_trajectory(x_0, x_f, b, c, t):
    x_t = x_0 + (x_f - x_0) / (1 + np.exp(-b * (t - c)))
    return x_t


def parse_urdf(file_path):
    robot = u2c.URDFparser()
    urdf_file_path = file_path
    robot.from_file(urdf_file_path)
    return robot


def get_robot_parameters(robot, root, tip, param="T_fk"):
    fk_dict = robot.get_forward_kinematics(root, tip)
    forward_kinematics = fk_dict[param]
    return forward_kinematics


def get_position(forward_kinematics):
    position = forward_kinematics[:3, 3]
    return position

def rotation_matrix_to_quaternion(R):
    w = ca.sqrt(1 + R[0, 0] + R[1, 1] + R[2, 2]) / 2
    x = (R[2, 1] - R[1, 2]) / (4 * w)
    y = (R[0, 2] - R[2, 0]) / (4 * w)
    z = (R[1, 0] - R[0, 1]) / (4 * w)
    return ca.vertcat(w, x, y, z)

def shift_timestep(step_horizon, t0, state_init, u, f):
    # state_init[8:16] = state_init[8:16] + u[:, 0] * step_horizon
    # state_init[0:8] = (
    #     state_init[0:8]
    #     + state_init[8:16] * step_horizon
    #     + 0.5 * u[:, 0] * (step_horizon * step_horizon)
    # )
    f_value = f(state_init, u[:, 0])
    next_state = ca.DM.full(f_value)
    # print("next_state")
    # print(next_state)
    t0 = t0 + step_horizon
    u0 = ca.horzcat(u[:, 1:], ca.reshape(u[:, -1], -1, 1))

    return t0, next_state, u0


urdf_filename = "/home/saksham/checkout/mas_ws/misc_ws/masters_project/python_t/urdf/franka_fr3.urdf"

franka_left = optas.RobotModel(
    urdf_filename=urdf_filename, name="robot", time_derivs=[1]
)
franka_right = optas.RobotModel(
    urdf_filename=urdf_filename, name="robot", time_derivs=[1]
)

frankal_base_position = [0.0, -0.75, 0.0, 0, 0, 1.57]
frankar_base_position = [0.0, 0.75, 0.0, 0, 0, -1.57]

franka_left.add_base_frame(
    "global_world", frankal_base_position[:3], frankal_base_position[3:6]
)
franka_right.add_base_frame(
    "global_world", frankar_base_position[:3], frankar_base_position[3:6]
)

tip = "fr3_grasptarget"
tip_right = "fr3_grasptarget"

# u_min_l = get_robot_parameters(franka_left, root, tip, "lower")
# u_max_l = get_robot_parameters(franka_left, root, tip, "upper")


# Define the MPC problem
prediction_horizon = 1  # Prediction horizon
dt = 0.1

# weights for MPC
Q_pos = 1
Q_orient = 1
Q_vel = 0.8

R_in = 0.001

# State: Joint Positions and Velocities
nx = 28

states = ca.SX.sym("states", nx)

st_p = states[0:14]  # first 7 for left robot
st_vel = states[14:28]

# r_par_l = ca.SX.sym("r_par_l", 7, 1)
# r_par_r = ca.SX.sym("r_par_r", 7, 1)
franka = rtb.models.Panda()

r_par_l = ca.vertcat(
    st_p[0:7],
)
r_par_r = ca.vertcat(
    st_p[7:14],
)

rob_param_l = ca.Function("rob_param_l", [st_p], [r_par_l])
rob_param_r = ca.Function("rob_param_r", [st_p], [r_par_r])
# Control: joint accelerations for both robots
nu = 14
inputs = ca.SX.sym("inputs", nu)

# matrix containing all states over all time steps +1 (each column is a state vector)
Q = ca.SX.sym("Q", nx, prediction_horizon + 1)
# matrix containing all the object positions over time
nobj = 6
# X = ca.SX.sym("x", nobj, prediction_horizon + 1)
# matrix containing all control actions over all time steps (each column is an action vector)
U = ca.SX.sym("U", nu, prediction_horizon)
# coloumn vector for storing initial state and target state(position only considered)

# Weight matrices
Q_w = ca.diagcat(Q_pos, Q_orient, Q_vel)
R = ca.diagcat(R_in)

# parameters for the nlp
P = ca.SX.sym("P", nobj + nx)  # P = 37
P_ref_x = P[0:3]
P_ref_x_vel = P[3:6]
P_st_init = P[6:]

# state update function
# check here
q_k_1 = st_p + st_vel * dt + 0.5 * inputs * (dt * dt)
q_dot_k_1 = st_vel + inputs * dt
RHS = ca.vertcat(ca.horzcat(q_k_1), ca.horzcat(q_dot_k_1))
state_update_f = ca.Function("state_update_f", [states, inputs], [RHS])

# forward kinematics mapping

f_kin_l = franka_left.get_global_link_transform_function(tip)
f_kin_r = franka_right.get_global_link_transform_function(tip)

# J_l = ca.jacobian(f_kin_l(rob_param_l(st_p))[:3, 3], st_p[0:7])

# J_r = ca.jacobian(f_kin_r(rob_param_r(st_p))[:3, 3], st_p[7:14])

# # # Create a CasADi function to compute the Jacobian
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
rho_l = 0.3
rho_r = 0.3

# Orientation constraint: Enforce trace constraint to keep orientation aligned
R_rho_1 = ca.SX.eye(3)  # Placeholder for the desired orientation matrix for robot 1
R_rho_2 = ca.SX.eye(3)  # Placeholder for the desired orientation matrix for robot 2

R_rho_1[0, 0] = -1.0
R_rho_1[2, 2] = -1.0

# R_rho_2[0, 0] = -1.0
# R_rho_2[1, 1] = -1.0

H_obj_l = ca.SX.eye(4)
H_obj_r = ca.SX.eye(4)


# obj_trans_l = ca.DM(
#     [
#         [1, 0, 0, -0.26],
#         [0, 1, 0, 0.0],
#         [0, 0, 1, 0.0],
#         [0, 0, 0, 1],
#     ]
# )

# obj_trans_r = ca.DM(
#     [
#         [-1, -0.054, -0.021, -0.26],
#         [0.053, -1, 0.03, 0.044],
#         [-0.023, 0.029, 1, -0.015],
#         [0, 0, 0, 1],
#     ]
# )

obj_trans_l = ca.DM(
    [
        [1, 0, 0, -0.26],
        [0, 1, 0, 0.0],
        [0, 0, 1, 0.0],
        [0, 0, 0, 1],
    ]
)

obj_trans_r = ca.DM(
    [
        [-1, -0.05, -0.02, -0.26],
        [0.05, -1, 0.03, 0.04],
        [-0.02, 0.03, 1, -0.02],
        [0, 0, 0, 1],
    ]
)

otg = Ruckig(7, 0.01)  # DoFs, control cycle
inp = InputParameter(7)
out = OutputParameter(7)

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

    v__l = (ca.mtimes(J__L,st[14:21]))[0:3]
    v__r = (ca.mtimes(J__R,st[21:28]))[0:3]

    # evaluation object properties
    ob_p = (fk_P_l + fk_P_r) / 2
    ob_vel = ((v__l) + (v__r)) / 2

    # object rotation frame
    R_object_world = fk__R_l

    # Transform end-effector to the object frame
    right_ee_object_frame = ca.mtimes(fk__r,obj_trans_r)
    left_ee_object_frame = ca.mtimes(fk__l,obj_trans_l)

    # object rotation frame
    R_object_world = fk__R_l

    #  Compute the rotation of each end effector in the object frame
    # R_x_r_object_frame = ca.mtimes(
    #     R_object_world.T, fk__R_r
    # )  # For Robot right's end effector
    # R_x_l_object_frame = ca.mtimes(
    #     R_object_world.T, fk__R_l
    # )  # For Robot left's end effector

    obj_pos_error = ob_p - P[0:3]  # reference position point
    obj_vel_error = ob_vel - P_ref_x_vel  # reference velocity

    cost_fn = (
        cost_fn
        + ca.sumsqr(obj_pos_error) * Q_pos
        + ca.sumsqr(obj_vel_error) * Q_vel
        + ca.sumsqr(con) * R_in
        + ca.sumsqr(st[14:28]) * 0.6
        # +  1 / (ca.sqrt(ca.det(J__L @ J__L.T)) + 0.001)
        # +  1 / (ca.sqrt(ca.det(J__R @ J__R.T)) + 0.001)
    )
    # + ca.sumsqr(st[14:]) * R_in
    st_next = Q[:, k + 1]

    st_next_Eul = state_update_f(st, con)

    
    print((st_next - st_next_Eul).size())
    # state update constraint
    g = ca.vertcat(g, st_next - st_next_Eul)
    

    grip_constraint = left_ee_object_frame[:3, 3] - right_ee_object_frame[:3, 3]
    g = ca.vertcat(g, grip_constraint[0])
    g = ca.vertcat(g, grip_constraint[1])
    g = ca.vertcat(g, grip_constraint[2])

    # # orientation constraint in object frame
    orientation_constraint = sc.Rotation.from_matrix(left_ee_object_frame[:3, :3]).as_quat() - sc.Rotation.from_matrix(right_ee_object_frame[:3, :3]).as_quat()
#     q_l = rotation_matrix_to_quaternion(left_ee_object_frame[:3, :3])
#     q_r = rotation_matrix_to_quaternion(right_ee_object_frame[:3, :3])

# # Constrain quaternion alignment (dot product close to 1 for alignment)
#     orientation_constraint = q_l - q_r
    g = ca.vertcat(g, orientation_constraint)
    # g = ca.vertcat(g, trace_constraint_l)
# check withoutr velocity constraint
ng = 7  # cooperative constraints

X = ca.DM([0.19535,  0.403243,  0.645812, -1.9764,  -0.340756, 2.28328, -1.2916, -0.588497, 0.595305, -0.0834809,
      -1.53305, 0.0046373, 2.10693,  -2.92486, 0,  0,  0, 0,  0, 0, 0, 0, 0, 0,
      0, 0, 0,  0,])
U_x = ca.DM([0,  0,  0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0,  0])
P_X = ca.DM([0.2, 0, 0.2, 0, 0, 0, 0.194258, 0.388206, 0.633934, -1.98912, -0.346367, 2.27348, -1.25901, -0.582912, 0.595072, -0.0653084, -1.54809, 0.0137538, 2.0949, -2.86952, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

g_check = ca.Function("g_check",[Q,U[:, 0],P],[g])

print(g_check(X,U_x,P_X))
y = g_check(X,U_x,P_X)
print(y.size())