import roboticstoolbox as rtb
import swift
import numpy as np
import time as toyboy
from time import time

import casadi as ca
import spatial_casadi as sc
import matplotlib.pyplot as plt
from spatialmath import SE3

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from dual_arm_mpc_formulation.solvers.casadi_solver.util import generate_robot_kinematics
from dual_arm_mpc_formulation.solvers.casadi_solver.dual_mpc_solver import generate_new_solver


def assign_limits(nx, prediction_horizon, nu):
    args = {}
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
    
    # print("lbx: ", lbx)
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
    lbx[
        nx * (prediction_horizon + 1) : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -15
    lbx[
        nx * (prediction_horizon + 1)
        + 1 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -7.5
    lbx[
        nx * (prediction_horizon + 1)
        + 2 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -10
    lbx[
        nx * (prediction_horizon + 1)
        + 3 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -12.5
    lbx[
        nx * (prediction_horizon + 1)
        + 4 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -15
    lbx[
        nx * (prediction_horizon + 1)
        + 5 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -20
    lbx[
        nx * (prediction_horizon + 1)
        + 6 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -20
    lbx[
        nx * (prediction_horizon + 1)
        + 7 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -15
    lbx[
        nx * (prediction_horizon + 1)
        + 8 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -7.5
    lbx[
        nx * (prediction_horizon + 1)
        + 9 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -10
    lbx[
        nx * (prediction_horizon + 1)
        + 10 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -12.5
    lbx[
        nx * (prediction_horizon + 1)
        + 11 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -15
    lbx[
        nx * (prediction_horizon + 1)
        + 12 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -20
    lbx[
        nx * (prediction_horizon + 1)
        + 13 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = -20
    #print("lbx: ", lbx)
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
    ubx[
        nx * (prediction_horizon + 1) : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 15
    ubx[
        nx * (prediction_horizon + 1)
        + 1 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 7.5
    ubx[
        nx * (prediction_horizon + 1)
        + 2 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 10
    ubx[
        nx * (prediction_horizon + 1)
        + 3 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 12.5
    ubx[
        nx * (prediction_horizon + 1)
        + 4 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 15
    ubx[
        nx * (prediction_horizon + 1)
        + 5 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 20
    ubx[
        nx * (prediction_horizon + 1)
        + 6 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 20
    ubx[
        nx * (prediction_horizon + 1)
        + 7 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 15
    ubx[
        nx * (prediction_horizon + 1)
        + 8 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 7.5
    ubx[
        nx * (prediction_horizon + 1)
        + 9 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 10
    ubx[
        nx * (prediction_horizon + 1)
        + 10 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 12.5
    ubx[
        nx * (prediction_horizon + 1)
        + 11 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 15
    ubx[
        nx * (prediction_horizon + 1)
        + 12 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 20
    ubx[
        nx * (prediction_horizon + 1)
        + 13 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 20
    
    ng = 7
    lbg = -1e-2 * ca.DM.ones(
        ((nx * (prediction_horizon + 1) + ng * prediction_horizon), 1)
    )  # constraints lower bound #previous (ng) * (prediction_horizon ) + ngT
    ubg = 1e-2 * ca.DM.ones(
        ((nx * (prediction_horizon + 1) + ng * prediction_horizon), 1)
    )  # constraints upper bound

    # for i in range(prediction_horizon):
    #     lbg[nx * (i + 1) + ng * i - 2] = 0
    #     lbg[nx * (i + 1) + ng * i - 1] = 0

    args = {
        "lbg": lbg,  # constraints lower bound
        "ubg": ubg,  # constraints upper bound
        "lbx": lbx,
        "ubx": ubx,
    }
    return args

def DM2Arr(dm):
    return np.array(dm.full())

def plot_trajectory(states, x_init, x_target):
    states_array = np.array(states)  # States over time

    # Define joint limits for visualization
    joint_position_limits = {
        "min": [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
        "max": [2.8973, 1.7628, 2.8973, 3.0718, 2.8973, 0.0175, 2.8973],
    }
    joint_velocity_limits = {
        "min": [-2.1750, -2.1750, -2.1750, -2.1750, -2.6100, -2.6100, -2.6100],
        "max": [2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100],
    }
    states_array = states_array[:, 0, :]  # Extract state trajectories for all joints
    q_l_trajectory = states_array[:7, :]  # Joint positions for the left robot
    q_r_trajectory = states_array[7:14, :]  # Joint positions for the right robot
    dq_l_trajectory = states_array[14:21, :]  # Joint velocities for the left robot
    dq_r_trajectory = states_array[21:28, :]  # Joint velocities for the right robot
    time = np.linspace(0, q_l_trajectory.shape[1] * dt, q_l_trajectory.shape[1])

    # Plot joint states
    fig, axs = plt.subplots(7, 2, figsize=(12, 18))  # 7 joints for 2 robots
    fig.suptitle("Joint States with Limits")

    for i in range(7):  # Iterate over joints
        axs[i, 0].plot(
            time,
            q_l_trajectory[i, :],
            label=f"Joint {i+1} Position (Left)",
            linewidth=2,
        )
        axs[i, 0].plot(
            time,
            dq_l_trajectory[i, :],
            label=f"Joint {i+1} Velocity (Left)",
            linewidth=2,
        )
        axs[i, 0].axhline(
            joint_position_limits["min"][i],
            color="red",
            linestyle="--",
            label="Position Min",
        )
        axs[i, 0].axhline(
            joint_position_limits["max"][i],
            color="green",
            linestyle="--",
            label="Position Max",
        )
        axs[i, 0].axhline(
            joint_velocity_limits["min"][i],
            color="orange",
            linestyle="--",
            label="Velocity Min",
        )
        axs[i, 0].axhline(
            joint_velocity_limits["max"][i],
            color="blue",
            linestyle="--",
            label="Velocity Max",
        )
        axs[i, 0].set_title(f"Left Robot: Joint {i+1}")
        axs[i, 0].legend()
        axs[i, 0].grid()

        axs[i, 1].plot(
            time,
            q_r_trajectory[i, :],
            label=f"Joint {i+1} Position (Right)",
            linewidth=2,
        )
        axs[i, 1].plot(
            time,
            dq_r_trajectory[i, :],
            label=f"Joint {i+1} Velocity (Right)",
            linewidth=2,
        )
        axs[i, 1].axhline(
            joint_position_limits["min"][i],
            color="red",
            linestyle="--",
            label="Position Min",
        )
        axs[i, 1].axhline(
            joint_position_limits["max"][i],
            color="green",
            linestyle="--",
            label="Position Max",
        )
        axs[i, 1].axhline(
            joint_velocity_limits["min"][i],
            color="orange",
            linestyle="--",
            label="Velocity Min",
        )
        axs[i, 1].axhline(
            joint_velocity_limits["max"][i],
            color="blue",
            linestyle="--",
            label="Velocity Max",
        )
        axs[i, 1].set_title(f"Right Robot: Joint {i+1}")
        axs[i, 1].legend()
        axs[i, 1].grid()

    plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust for title
    plt.show()

    positions = np.array([[float(x[0]), float(x[1]), float(x[2])] for x in x_init])
    quaternions = np.array(
        [[float(x[3]), float(x[4]), float(x[5]), float(x[6])] for x in x_init]
    )

    # Extract position and quaternion for target
    target_pos = np.array([float(x_target[0]), float(x_target[1]), float(x_target[2])])
    target_quat = np.array(
        [float(x_target[3]), float(x_target[4]), float(x_target[5]), float(x_target[6])]
    )

    # ----------------------
    # Figure 1: Position and Orientation
    # ----------------------
    # Time axis
    time_steps = np.arange(len(x_init)) * dt
    fig, (ax_pos, ax_ori) = plt.subplots(1, 2, figsize=(14, 6))

    # Position Plot
    ax_pos.plot(time_steps, positions[:, 0], label="X", linewidth=2)
    ax_pos.plot(time_steps, positions[:, 1], label="Y", linewidth=2)
    ax_pos.plot(time_steps, positions[:, 2], label="Z", linewidth=2)
    ax_pos.axhline(
        y=target_pos[0], color="r", linestyle="--", linewidth=1, label="Target X"
    )
    ax_pos.axhline(
        y=target_pos[1], color="g", linestyle="--", linewidth=1, label="Target Y"
    )
    ax_pos.axhline(
        y=target_pos[2], color="b", linestyle="--", linewidth=1, label="Target Z"
    )
    ax_pos.set_title("Position Over Time", fontsize=16)
    ax_pos.set_xlabel("Time [s]", fontsize=14)
    ax_pos.set_ylabel("Position [m]", fontsize=14)
    ax_pos.tick_params(axis="both", which="major", labelsize=12)
    ax_pos.legend(fontsize=10)

    # Orientation (Quaternion) Plot
    labels = ["q_x", "q_y", "q_z", "q_w"]
    colors = ["tab:orange", "tab:green", "tab:purple", "tab:brown"]
    for i in range(4):
        ax_ori.plot(
            time_steps, quaternions[:, i], label=labels[i], linewidth=2, color=colors[i]
        )
        ax_ori.axhline(y=target_quat[i], color=colors[i], linestyle="--", linewidth=1)

    ax_ori.set_title("Orientation (Quaternion)", fontsize=16)
    ax_ori.set_xlabel("Time [s]", fontsize=14)
    ax_ori.set_ylabel("Quaternion Value", fontsize=14)
    ax_ori.tick_params(axis="both", which="major", labelsize=12)
    ax_ori.legend(fontsize=10)

    plt.tight_layout()
    plt.show()

    # ----------------------
    # Figure 2: 3D Trajectory
    # ----------------------
    fig2 = plt.figure(figsize=(10, 8))
    ax3d = fig2.add_subplot(111, projection="3d")

    ax3d.plot(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        label="Trajectory",
        linewidth=2,
        color="black",
    )
    ax3d.scatter(
        positions[0, 0],
        positions[0, 1],
        positions[0, 2],
        color="green",
        label="Start",
        s=150,
    )
    ax3d.scatter(
        target_pos[0], target_pos[1], target_pos[2], color="red", label="Target", s=150
    )

    ax3d.set_title("3D Trajectory", fontsize=16)
    ax3d.set_xlabel("X", fontsize=14)
    ax3d.set_ylabel("Y", fontsize=14)
    ax3d.set_zlabel("Z", fontsize=14)
    ax3d.tick_params(axis="both", which="major", labelsize=12)
    ax3d.legend(fontsize=12)

    plt.tight_layout()
    plt.show()

    # Compute the index and value of the worst (maximum) cycle time
    worst_idx = np.argmax(mpc_cycles)
    worst_time = mpc_cycles[worst_idx]
    
    # Figure 3: MPC Cycle Times Bar Plot
    fig3, ax_bar = plt.subplots(figsize=(10, 5))
    bars = ax_bar.bar(range(len(mpc_cycles)), mpc_cycles, color='skyblue')
    
    # Highlight the worst cycle time
    bars[worst_idx].set_color('red')
    ax_bar.annotate(f'Worst: {worst_time:.3f}s',
                    xy=(worst_idx, worst_time),
                    xytext=(worst_idx, worst_time + 0.01),
                    ha='center', fontsize=12, color='red',
                    arrowprops=dict(facecolor='red', shrink=0.05))
    
    # Labels and formatting
    ax_bar.set_title('MPC Cycle Times per Iteration', fontsize=16)
    ax_bar.set_xlabel('Iteration', fontsize=14)
    ax_bar.set_ylabel('Time [s]', fontsize=14)
    ax_bar.tick_params(axis='both', which='major', labelsize=12)
    
    plt.tight_layout()
    plt.show()

def visualize_trajectory(states):

    states_array = np.array(states)  # States over time
   
    franka_l = rtb.models.Panda()
    franka_r = rtb.models.Panda()

    # Define the base positions for the robots
    franka_l.base = SE3(
        frankal_base_position[0], frankal_base_position[1], frankal_base_position[2]
    ) * SE3.RPY(
        frankal_base_position[3], frankal_base_position[4], frankal_base_position[5]
    )
    franka_r.base = SE3(
        frankar_base_position[0], frankar_base_position[1], frankar_base_position[2]
    ) * SE3.RPY(
        frankar_base_position[3], frankar_base_position[4], frankar_base_position[5]
    )

    # Initialize Swift environment
    env = swift.Swift()
    env.launch(realtime=True)

    # Add robots to the environment
    env.add(franka_l)
    env.add(franka_r)

    # Set initial joint configurations
    franka_l.q = np.array(
        [
            0,
            -0.7853981633974483,
            0,
            -2.356194490192345,
            0,
            1.5707963267948966,
            0.7853981633974483,
        ]
    )
    franka_r.q = np.array(
        [
            0,
            -0.7853981633974483,
            0,
            -2.356194490192345,
            0,
            1.5707963267948966,
            0.7853981633974483,
        ]
    )

    states_array = states_array[:, 0, :]  # Extract state trajectories for all joints
    q_l_trajectory = states_array[:7, :]  # Joint positions for the left robot
    q_r_trajectory = states_array[7:14, :]  # Joint positions for the right robot
    dq_l_trajectory = states_array[14:21, :]  # Joint velocities for the left robot
    dq_r_trajectory = states_array[21:28, :]  # Joint velocities for the right robot

    for i in range(q_l_trajectory.shape[1]):
        # Set joint positions and velocities for the left robot
        franka_l.q = q_l_trajectory[:, i]
        franka_l.qd = dq_l_trajectory[:, i]

        # Set joint positions and velocities for the right robot
        franka_r.q = q_r_trajectory[:, i]
        franka_r.qd = dq_r_trajectory[:, i]

        # Step the simulation environment
        env.step()

        # Adjust timing to match real-time simulation
        toyboy.sleep(0.1)

if __name__ == "__main__":

    # get robot models
    frankal_base_position = [0.0, -0.58, 0.0, 0, 0, 1.57]
    frankar_base_position = [0.0, 0.58, 0.0, 0, 0, -1.57]
    tip = "fr3_hand"
    franka_left = generate_robot_kinematics.RobotProperties(
        frankal_base_position, "franka_left", tip, True
    )
    franka_right = generate_robot_kinematics.RobotProperties(
        frankar_base_position, "franka_right", tip, True
    )

    # robot kinematics
    f_kin_l = franka_left.robot_forward_kinematics_function()
    f_kin_r = franka_right.robot_forward_kinematics_function()
    j_kin_l = franka_left.robot_jacobian_function()
    j_kin_r = franka_right.robot_jacobian_function()
    nx = 28
    nu = 14

    # generate robot dyanamcis and mpc parameters
    mpc_iter = 0
    solved = 0
    mpc_cycles = []
    sim_time = 10
    prediction_horizon = 3
    dt = 0.1
    dual_mpc_solver = generate_new_solver(False, prediction_horizon)

    args = assign_limits(
        nx,
        prediction_horizon,
        nu,
    )

    # initial conditions
    q_init = ca.DM(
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
            0.0
        ]
    )
    
    Q0 = ca.repmat(q_init, 1, prediction_horizon + 1)
    u0 = ca.DM.zeros((nu, prediction_horizon))
   
    # target consitions
    obj_init_pose = franka_left.get_obj_pose(q_init[0:7])
    obj_init_vel = ca.DM([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    theta_euler = [0.0, 0.1, 0.0]
    x_quat_target = sc.Rotation.from_euler(
        "xyz",
        theta_euler,
    ).as_quat()
    x_pose_target = ca.DM(
        [
            0.0,
            0.0,
            0.4,
            x_quat_target[0],
            x_quat_target[1],
            x_quat_target[2],
            x_quat_target[3],
        ]
    )
    x_vel_target = ca.DM([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # plotting things
    cat_states = DM2Arr(Q0)
    cat_controls = DM2Arr(u0[:, 0]).reshape(1, -1)
    cat_x_init = [obj_init_pose]

    main_loop = time()
    while (
        (ca.norm_2(obj_init_pose[0:3] - x_pose_target[0:3]) > 1e-4)
        and (ca.norm_2(obj_init_pose[3:7] - x_pose_target[3:7]) > 1e-4)
        and (mpc_iter * dt < sim_time)
    ):
        t1 = time()

        args["p"] = ca.vertcat(x_pose_target, x_vel_target, q_init)

        args["x0"] = ca.vertcat(
            ca.reshape(Q0, nx * (prediction_horizon + 1), 1),
            ca.reshape(u0, nu * prediction_horizon, 1),
        )
        sol = dual_mpc_solver(
            x0=args["x0"],
            lbx=args["lbx"],
            ubx=args["ubx"],
            lbg=args["lbg"],
            ubg=args["ubg"],
            p=args["p"],
        )
        status = dual_mpc_solver.stats()

        u = ca.reshape(sol["x"][nx * (prediction_horizon + 1) :], nu, prediction_horizon)

        Q0 = ca.reshape(
            sol["x"][: nx * (prediction_horizon + 1)], nx, prediction_horizon + 1
        )

        if status["return_status"] == "Solve_Succeeded":
            
            solved = solved + 1
            cat_states = np.dstack((cat_states, DM2Arr(Q0)))
            cat_controls = np.vstack((cat_controls, DM2Arr(u[:, 0]).reshape(1, -1)))
            q_init = Q0[:, 3]

            t2 = time()
            mpc_cycles.append(t2 - t1)

            Q0 = ca.horzcat(Q0[:, 1:], ca.reshape(Q0[:, -1], -1, 1))
            u0 = ca.horzcat(
                u[:, 1:],  # Slice from 2nd to last column
                ca.reshape(u[:, -1], -1, 1),  # Last column reshaped to (n_u, 1)
            )

            obj_init_pose = franka_left.get_obj_pose(q_init[0:7])
            print(obj_init_pose)
            cat_x_init.append(obj_init_pose)

            mpc_iter = mpc_iter + 1

    main_loop_time = time()
    main_loop_time = main_loop_time - main_loop
    final_error = ca.norm_2(obj_init_pose - x_pose_target)
    print("final_error: ",final_error)
    print("main_loop_time: ",main_loop_time)

    plot_trajectory(cat_states, cat_x_init, x_pose_target)
    visualize_trajectory(cat_states)
