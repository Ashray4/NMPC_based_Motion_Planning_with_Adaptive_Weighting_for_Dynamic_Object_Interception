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

    f_value = f(state_init, u[:, 0])
    next_state = ca.DM.full(f_value)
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


# Define the MPC problem
prediction_horizon = 3  # Prediction horizon
dt = 0.1

# weights for MPC
Q_pos = 1
Q_orient = 1
Q_vel = 0.8

R_in = 0.01

# State: Joint Positions and Velocities
nx = 28

states = ca.SX.sym("states", nx)

st_p = states[0:14]  # first 7 for left robot
st_vel = states[14:28]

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


    obj_pos_error = ob_p - P[0:3]  # reference position point
    obj_vel_error = ob_vel - P_ref_x_vel  # reference velocity

    cost_fn = (
        cost_fn 
        + ca.sumsqr(obj_pos_error) * Q_pos
        + ca.sumsqr(obj_vel_error) * 0.9
        + ca.sumsqr(con) * R_in

    )

    st_next = Q[:, k + 1]

    st_next_Eul = state_update_f(st, con)

    # state update constraint
    g = ca.vertcat(g, st_next - st_next_Eul)
    

    grip_constraint = left_ee_object_frame[:3, 3] - right_ee_object_frame[:3, 3]
    g = ca.vertcat(g, grip_constraint[0])
    g = ca.vertcat(g, grip_constraint[1])
    g = ca.vertcat(g, grip_constraint[2])

    # # orientation constraint in object frame
    orientation_constraint = sc.Rotation.from_matrix(left_ee_object_frame[:3, :3]).as_quat() - sc.Rotation.from_matrix(right_ee_object_frame[:3, :3]).as_quat()

# # Constrain quaternion alignment (dot product close to 1 for alignment)
    g = ca.vertcat(g, orientation_constraint)

ng = 7  # cooperative constraints

    

OPT_variables = ca.vertcat(
    Q.reshape(
        (-1, 1)
    ),  # Example: 3x11 ---> 33x1 where 3=states, 11=prediction_horizon+1
    U.reshape((-1, 1)),
)
print(OPT_variables.size())

print(OPT_variables)

nlp_prob = {"f": cost_fn, "x": OPT_variables, "g": g, "p": P}

opts = {
    "ipopt": {
        "max_iter": 100,
        "print_level": 5,
        "acceptable_tol": 1e-1,
        "acceptable_obj_change_tol": 1e-2,
        "linear_solver": "mumps",
        "output_file": "dual_mpc_python.txt"
    },
    "print_time": 1,
}

# #input and forward kinematics constraints
solver = ca.nlpsol("solver", "ipopt", nlp_prob, opts)

solver.generate_dependencies("mpc_solver_dependencies.c ")

lbx = ca.DM.zeros((nx * (prediction_horizon + 1) + nu * prediction_horizon, 1))
ubx = ca.DM.zeros((nx * (prediction_horizon + 1) + nu * prediction_horizon, 1))


# lower bounds for joints position
lbx[0 : nx * (prediction_horizon + 1) : nx] = -2.8973
lbx[1 : nx * (prediction_horizon + 1) : nx] = -1.7628
lbx[2 : nx * (prediction_horizon + 1) : nx] = -2.8973
lbx[3 : nx * (prediction_horizon + 1) : nx] = -3.0718
lbx[4 : nx * (prediction_horizon + 1) : nx] = -2.8973
lbx[5 : nx * (prediction_horizon + 1) : nx] = -0.0175
lbx[6 : nx * (prediction_horizon + 1) : nx] = -2.8973
lbx[7 : nx * (prediction_horizon + 1) : nx] = -2.8973
lbx[8 : nx * (prediction_horizon + 1) : nx] = -1.7628
lbx[9 : nx * (prediction_horizon + 1) : nx] = -2.8973
lbx[10 : nx * (prediction_horizon + 1) : nx] = -3.0718
lbx[11 : nx * (prediction_horizon + 1) : nx] = -2.8973
lbx[12 : nx * (prediction_horizon + 1) : nx] = -0.0175
lbx[13 : nx * (prediction_horizon + 1) : nx] = -2.8973

# lower bounds for joints velocity
lbx[14 : nx * (prediction_horizon + 1) : nx] = -2.1750
lbx[15 : nx * (prediction_horizon + 1) : nx] = -2.1750
lbx[16 : nx * (prediction_horizon + 1) : nx] = -2.1750
lbx[17 : nx * (prediction_horizon + 1) : nx] = -2.1750
lbx[18 : nx * (prediction_horizon + 1) : nx] = -2.6100
lbx[19 : nx * (prediction_horizon + 1) : nx] = -2.6100
lbx[20 : nx * (prediction_horizon + 1) : nx] = -2.6100
lbx[21 : nx * (prediction_horizon + 1) : nx] = -2.1750
lbx[22 : nx * (prediction_horizon + 1) : nx] = -2.1750
lbx[23 : nx * (prediction_horizon + 1) : nx] = -2.1750
lbx[24 : nx * (prediction_horizon + 1) : nx] = -2.1750
lbx[25 : nx * (prediction_horizon + 1) : nx] = -2.6100
lbx[26 : nx * (prediction_horizon + 1) : nx] = -2.6100
lbx[27 : nx * (prediction_horizon + 1) : nx] = -2.6100


# lower bounds for joints inputs
lbx[nx * (prediction_horizon + 1)     :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -15
lbx[nx * (prediction_horizon + 1) + 1 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -7.5
lbx[nx * (prediction_horizon + 1) + 2 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -10
lbx[nx * (prediction_horizon + 1) + 3 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -12.5
lbx[nx * (prediction_horizon + 1) + 4 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -15
lbx[nx * (prediction_horizon + 1) + 5 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -20
lbx[nx * (prediction_horizon + 1) + 6 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -20
lbx[nx * (prediction_horizon + 1) + 7 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -15
lbx[nx * (prediction_horizon + 1) + 8 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -7.5
lbx[nx * (prediction_horizon + 1) + 9 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -10
lbx[nx * (prediction_horizon + 1) + 10:nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -12.5
lbx[nx * (prediction_horizon + 1) + 11:nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -15
lbx[nx * (prediction_horizon + 1) + 12:nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -20
lbx[nx * (prediction_horizon + 1) + 13:nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = -20
print("lbx: ", lbx)
# upper bounds for joints position
ubx[0 : nx * (prediction_horizon + 1) : nx] = 2.8973
ubx[1 : nx * (prediction_horizon + 1) : nx] = 1.7628
ubx[2 : nx * (prediction_horizon + 1) : nx] = 2.8973
ubx[3 : nx * (prediction_horizon + 1) : nx] = -0.0698
ubx[4 : nx * (prediction_horizon + 1) : nx] = 2.8973
ubx[5 : nx * (prediction_horizon + 1) : nx] = 3.7525
ubx[6 : nx * (prediction_horizon + 1) : nx] = 2.8973
ubx[7 : nx * (prediction_horizon + 1) : nx] = 2.8973
ubx[8 : nx * (prediction_horizon + 1) : nx] = 1.7628
ubx[9 : nx * (prediction_horizon + 1) : nx] = 2.8973
ubx[10 : nx * (prediction_horizon + 1) : nx] = -0.0698
ubx[11 : nx * (prediction_horizon + 1) : nx] = 2.8973
ubx[12 : nx * (prediction_horizon + 1) : nx] = 3.7525
ubx[13 : nx * (prediction_horizon + 1) : nx] = 2.8973

# upper bounds for joints velocity
ubx[14 : nx * (prediction_horizon + 1) : nx] = 2.1750
ubx[15 : nx * (prediction_horizon + 1) : nx] = 2.1750
ubx[16 : nx * (prediction_horizon + 1) : nx] = 2.1750
ubx[17 : nx * (prediction_horizon + 1) : nx] = 2.1750
ubx[18 : nx * (prediction_horizon + 1) : nx] = 2.6100
ubx[19 : nx * (prediction_horizon + 1) : nx] = 2.6100
ubx[20 : nx * (prediction_horizon + 1) : nx] = 2.6100
ubx[21 : nx * (prediction_horizon + 1) : nx] = 2.1750
ubx[22 : nx * (prediction_horizon + 1) : nx] = 2.1750
ubx[23 : nx * (prediction_horizon + 1) : nx] = 2.1750
ubx[24 : nx * (prediction_horizon + 1) : nx] = 2.1750
ubx[25 : nx * (prediction_horizon + 1) : nx] = 2.6100
ubx[26 : nx * (prediction_horizon + 1) : nx] = 2.6100
ubx[27 : nx * (prediction_horizon + 1) : nx] = 2.6100

# upper bounds for joints inputs
ubx[nx * (prediction_horizon + 1)     :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 15
ubx[nx * (prediction_horizon + 1) + 1 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 7.5
ubx[nx * (prediction_horizon + 1) + 2 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 10
ubx[nx * (prediction_horizon + 1) + 3 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 12.5
ubx[nx * (prediction_horizon + 1) + 4 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 15
ubx[nx * (prediction_horizon + 1) + 5 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 20
ubx[nx * (prediction_horizon + 1) + 6 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 20
ubx[nx * (prediction_horizon + 1) + 7 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 15
ubx[nx * (prediction_horizon + 1) + 8 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 7.5
ubx[nx * (prediction_horizon + 1) + 9 :nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 10
ubx[nx * (prediction_horizon + 1) + 10:nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 12.5
ubx[nx * (prediction_horizon + 1) + 11:nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 15
ubx[nx * (prediction_horizon + 1) + 12:nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 20
ubx[nx * (prediction_horizon + 1) + 13:nx * (prediction_horizon + 1) + (nu*prediction_horizon) : nu] = 20



lbg = -1e-2 * ca.DM.ones(
    (nx * (prediction_horizon + 1) + ng * prediction_horizon, 1)
)  # constraints lower bound #previous (ng) * (prediction_horizon ) + ngT
ubg = 1e-2 * ca.DM.ones(
    (nx * (prediction_horizon + 1) + ng * prediction_horizon, 1)
)  # constraints upper bound


args = {
    "lbg": lbg,  # constraints lower bound
    "ubg": ubg,  # constraints upper bound
    "lbx": lbx,
    "ubx": ubx,
}

t0 = 0

q_init = ca.DM(
    [
        0.194258, 0.388206, 0.633934, -1.98912, -0.346367, 2.27348, -1.2916, -0.582912, 0.595072, -0.0653084, -1.54809, 0.0137538, 2.0949, -2.92486,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
        1e-2,
    ]
)

t_fk_l_init = f_kin_l(rob_param_l(q_init[0:14]))[:3, 3]
t_fk_r_init = f_kin_r(rob_param_r(q_init[0:14]))[:3, 3]


x_init = (t_fk_l_init + t_fk_r_init) / 2
print(x_init)
x_target = ca.DM([0.0, 0.0, 0.40 ])

x_v_target = ca.DM([0.0, 0.0, 0.0])


Q0 = ca.repmat(q_init, 1, prediction_horizon + 1)
T = ca.DM(t0)

u0 = ca.DM.zeros((nu, prediction_horizon))  # initial control

P0 = ca.DM.zeros(nu + nx)


mpc_iter = 0
times = np.array([[0]])

sim_time = 20  # simulation time


cat_states = DM2Arr(Q0)
cat_controls = DM2Arr(u0[:, 0])
times = np.array([[0]])
cat_x_init = DM2Arr(x_init)


t = ca.DM(t0)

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
        [-1, -0.054, -0.021, -0.26],
        [0.053, -1, 0.03, 0.044],
        [-0.023, 0.029, 1, -0.015],
        [0, 0, 0, 1],
    ]
)

solved = 0

# Define the number of points
num_points = 100

# Define the ranges
x_range = (-0.3, 0.3)
y_range = (-0.3, 0.3)
z_range = (0.2, 0.5)

# Generate random points
x_points = np.random.uniform(x_range[0], x_range[1], num_points)
y_points = np.random.uniform(y_range[0], y_range[1], num_points)
z_points = np.random.uniform(z_range[0], z_range[1], num_points)

def mpc_solver(arg,x_tar,x_v_tar,x_in,Q_0,U_0,Q_IN):
    main_loop = time()  # return time in sec
    t_0 = 0
    mpc_iter = 0
    solved= 0
    mpc_cycles = []
    while (ca.norm_2(x_in - x_tar) > 3*1e-2) and (mpc_iter * dt < sim_time):
        t1 = time()
        arg["p"] = ca.vertcat(
            x_tar, x_v_tar, Q_IN
        )  # current state  # target state
        arg["x0"] = ca.vertcat(
            ca.reshape(Q_0, nx * (prediction_horizon + 1), 1),
            ca.reshape(U_0, nu * prediction_horizon, 1),
        )
        
        print("x_init")
        print(x_in)

        # print("x0 size : ",args["x0"].size())
        # print("x0 : ",args["x0"].size())

        sol = solver(
            x0=arg["x0"],
            lbx=arg["lbx"],
            ubx=arg["ubx"],
            lbg=arg["lbg"],
            ubg=arg["ubg"],
            p=arg["p"],
        )
        status = solver.stats()

        U_T = ca.reshape(
            sol["x"][nx * (prediction_horizon + 1) :], nu, prediction_horizon
        
        )

        Q_0 = ca.reshape(
            sol["x"][: nx * (prediction_horizon + 1)], nx, prediction_horizon + 1
        )
        if status['return_status'] == "Solve_Succeeded" or status['return_status'] =="Solved_To_Acceptable_Level":
           
            solved=solved+1
            Q_IN = Q_0[:, 3]
            
        else:
            t_0, Q_IN, U_0 = shift_timestep(dt, t_0, Q_IN, U_T, state_update_f)
        Q_0 = ca.horzcat(Q_0[:, 1:], ca.reshape(Q_0[:, -1], -1, 1))

        
        t2 = time()
        
        mpc_cycles.append(t2 - t1)

        x_init_l = (f_kin_l(rob_param_l(Q_IN[0:14]))) @ obj_trans_l

        x_init_r = (f_kin_r(rob_param_r(Q_IN[0:14]))) @ obj_trans_r

        x_in = (x_init_l[:3, 3] + x_init_r[:3, 3]) / 2
        print("After Computation")
        print(x_in)

        mpc_iter = mpc_iter + 1

    main_loop_time = time()

    main_loop_time = main_loop_time - main_loop
    return solved,x_in,mpc_iter,main_loop_time,mpc_cycles
    
if __name__ == "__main__":
    x_error_list = []
    solved_list = []
    total_iteration_time = []
    worst_case_mpc_cycles = []
    for i in range(num_points):
        x_target = ca.DM([x_points[i],y_points[i], z_points[i] ])

        solved,x_res,mpc_iter,times,mpc_cycles = mpc_solver(args,x_target,x_v_target,x_init,Q0,u0,q_init)

        solved_list.append(float((solved/mpc_iter)*100))
        x_error_list.append(float(ca.norm_2(x_res- x_target)))
        total_iteration_time.append(float(times))
        worst_case_mpc_cycles.append(float(max(mpc_cycles)))

    
# Compute statistics
mean_error = np.mean(x_error_list)
mean_iterations = np.mean(solved_list)
total_time = np.sum(total_iteration_time)
worst_case_cycle = np.max(worst_case_mpc_cycles)
# Plot the lists in subplots
fig, axes = plt.subplots(4, 1, figsize=(8, 12))

# Bar plot for solved percentage
axes[0].bar(range(num_points), solved_list, color='b')
axes[0].axhline(mean_iterations, color='r', linestyle='dashed', linewidth=2, label=f'Mean: {mean_iterations:.4f}')
axes[0].legend()
axes[0].set_title("Solved Percentage")
axes[0].set_xlabel("Points")
axes[0].set_ylabel("Solved (%)")

# Bar plot for total iteration time
axes[1].bar(range(num_points), total_iteration_time, color='g')
axes[1].axhline(total_time / num_points, color='r', linestyle='dashed', linewidth=2, label=f'Mean: {total_time / num_points:.4f}')
axes[1].legend()
axes[1].set_title("Total Iteration Time")
axes[1].set_xlabel("Points")
axes[1].set_ylabel("Time (s)")

# Bar plot for final error
axes[2].bar(range(num_points), x_error_list, color='r')
axes[2].axhline(mean_error, color='b', linestyle='dashed', linewidth=2, label=f'Mean: {mean_error:.4f}')
axes[2].legend()
axes[2].set_title("Final Error")
axes[2].set_xlabel("Points")
axes[2].set_ylabel("Error")

axes[3].bar(range(num_points), worst_case_mpc_cycles, color='r')
axes[3].axhline(worst_case_cycle, color='b', linestyle='dashed', linewidth=2, label=f'worst_case_cycle: {worst_case_cycle:.4f}')
axes[3].legend()
axes[3].set_title("Worst case MPC cycles")
axes[3].set_xlabel("Points")
axes[3].set_ylabel("Cycle time (s)")

# Overall title
fig.suptitle("Solver Performance for random configuration near box limits  ")

# Show statistics
print(f"Mean Error: {mean_error}")
print(f"Mean Solved Iterations: {mean_iterations}")
print(f"Total Iteration Time: {total_time}")
print(f"Worst case MPC cycle: {worst_case_cycle}")

plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.show()

#Solver Performance for random valid configuration(worst) 0.055
