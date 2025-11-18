import roboticstoolbox as rtb
import swift
import numpy as np
import time as toyboy
from time import time

import casadi as ca
import spatial_casadi as sc
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from spatialmath import SE3

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from dual_arm_mpc_formulation.solvers.casadi_solver.util import (
    generate_robot_kinematics,
)
from dual_arm_mpc_formulation.solvers.casadi_solver.dual_mpc_solver import (
    generate_new_solver,
)


def robot_dynamics_model(states, inputs, ndof, dt):

    st_p = states[0:ndof]
    st_vel = states[ndof : 2 * ndof]

    # state update functions
    q_k = st_p + st_vel * dt + 0.5 * inputs * (dt * dt)
    q_dot_k = st_vel + inputs * dt

    RHS = ca.vertcat(ca.horzcat(q_k), ca.horzcat(q_dot_k))

    return RHS


def assign_limits(nx, prediction_horizon, nu, end_cost=False):
    args = {}
    terminal = 0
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
    if end_cost:
        terminal = 1

    lbg = -1e-2 * ca.DM.ones(
        (nx * (prediction_horizon + 1) + ng * prediction_horizon + terminal, 1)
    )  # constraints lower bound #previous (ng) * (prediction_horizon ) + ngT
    ubg = 1e-2 * ca.DM.ones(
        (nx * (prediction_horizon + 1) + ng * prediction_horizon + terminal, 1)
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


def plot_trajectory(
    positions_l,
    positions_r,
    velocities_l,
    velocities_r,
    cat_controls,
    cat_x_init,
    x_target,
):

    # Define joint limits for visualization
    joint_position_limits = {
        "min": [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
        "max": [2.8973, 1.7628, 2.8973, 3.0718, 2.8973, 3.7525, 2.8973],
    }
    joint_velocity_limits = {
        "min": [-2.1750, -2.1750, -2.1750, -2.1750, -2.6100, -2.6100, -2.6100],
        "max": [2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100],
    }

    q_l_trajectory = positions_l  # Joint positions for the left robot
    q_r_trajectory = positions_r  # Joint positions for the right robot
    dq_l_trajectory = velocities_l  # Joint velocities for the left robot
    dq_r_trajectory = velocities_r  # Joint velocities for the right robot
    print(q_l_trajectory.shape)
    time = np.arange(0.0, q_l_trajectory.shape[0] * dt, dt)
    # print(time)
    # print(q_l_trajectory.size)
    # Plot joint states
    # ---- Left Robot Figure ----

    fig = plt.figure(figsize=(14, 14), constrained_layout=True)
    #fig.suptitle("Left Robot: Joint States with Limits", fontsize=16)
    plt.rc('font', size=15)
    gs = gridspec.GridSpec(7, 6, figure=fig)  # 3 rows × 2 cols + 1 full-width row for Joint 7
    plt.suptitle("Left Robot",fontsize=26)
    axs = []
    count = 0
    for i in range(0,6,2):
        for q in range(0,6,2):
         if count < 6:
            ax1 = plt.subplot(gs[i:i+2, q:q+2])
            ax1.scatter(time, q_l_trajectory[:, count], linewidth=1 ,color="red")
            ax1.scatter(time, dq_l_trajectory[:, count], linewidth=1,color="blue")
            ax1.axhline(joint_position_limits["min"][count], color="red", linestyle="--",linewidth=2)
            ax1.axhline(joint_position_limits["max"][count], color="green", linestyle="--",linewidth=2)
            ax1.axhline(joint_velocity_limits["min"][count], color="black", linestyle="--",linewidth=2)
            ax1.axhline(joint_velocity_limits["max"][count], color="blue", linestyle="--",linewidth=2)
            ax1.set_title(f"Joint {count+1}: Position and Velocity", fontsize=16)
            ax1.grid(True)
            count= count + 1
         else:
            ax1 = plt.subplot(gs[4:6, 2:4])
            ax1.scatter(time, q_l_trajectory[:, count], linewidth=1 ,color="red")
            ax1.scatter(time, dq_l_trajectory[:, count], linewidth=1,color="blue")
            ax1.axhline(joint_position_limits["min"][count], color="red", linestyle="--",linewidth=2)
            ax1.axhline(joint_position_limits["max"][count], color="green", linestyle="--",linewidth=2)
            ax1.axhline(joint_velocity_limits["min"][count], color="black", linestyle="--",linewidth=2)
            ax1.axhline(joint_velocity_limits["max"][count], color="blue", linestyle="--",linewidth=2)
            ax1.set_title(f"Joint {count+1}: Position and Velocity", fontsize=16)
            ax1.grid(True)
            break

    legend_ax = fig.add_subplot(gs[6, 0:6])  # spans entire bottom row
    legend_ax.axis("off")  # Hide axes

    # Define custom handles for the legend
    custom_lines = [
        Line2D([0], [0], color="red", lw=2, label="Position"),
        Line2D([0], [0], color="blue", lw=2, label="Velocity"),
        Line2D([0], [0], color="red", linestyle="--", lw=2, label="Position Min"),
        Line2D([0], [0], color="green", linestyle="--", lw=2, label="Position Max"),
        Line2D([0], [0], color="black", linestyle="--", lw=2, label="Velocity Min"),
        Line2D([0], [0], color="blue", linestyle="--", lw=2, label="Velocity Max"),
    ]
    legend_ax.legend(
        handles=custom_lines,
        loc="center",
        ncol=3,
        fontsize=16,
        frameon=False
    )
    
    plt.show()
    fig = plt.figure(figsize=(14, 14), constrained_layout=True)
    fig.suptitle("Right Robot", fontsize=26)
    
    gs = gridspec.GridSpec(7, 6, figure=fig)  # 3 rows × 2 cols + 1 full-width row for Joint 7
    

    axs = []
    count = 0
    for i in range(0,6,2):
        for q in range(0,6,2):
         if count < 6:
            ax1 = plt.subplot(gs[i:i+2, q:q+2])
            ax1.scatter(time, q_r_trajectory[:, count], linewidth=1 ,color="red")
            ax1.scatter(time, dq_r_trajectory[:, count], linewidth=1,color="blue")
            ax1.axhline(joint_position_limits["min"][count], color="red", linestyle="--",linewidth=2)
            ax1.axhline(joint_position_limits["max"][count], color="green", linestyle="--",linewidth=2)
            ax1.axhline(joint_velocity_limits["min"][count], color="black", linestyle="--",linewidth=2)
            ax1.axhline(joint_velocity_limits["max"][count], color="blue", linestyle="--",linewidth=2)
            ax1.set_title(f"Joint {count+1}: Position and Velocity", fontsize=16)
            ax1.grid(True)
            count= count + 1
         else:
            ax1 = plt.subplot(gs[4:6, 2:4])
            ax1.scatter(time, q_r_trajectory[:, count], linewidth=1 ,color="red")
            ax1.scatter(time, dq_r_trajectory[:, count], linewidth=1,color="blue")
            ax1.axhline(joint_position_limits["min"][count], color="red", linestyle="--",linewidth=2)
            ax1.axhline(joint_position_limits["max"][count], color="green", linestyle="--",linewidth=2)
            ax1.axhline(joint_velocity_limits["min"][count], color="black", linestyle="--",linewidth=2)
            ax1.axhline(joint_velocity_limits["max"][count], color="blue", linestyle="--",linewidth=2)
            ax1.set_title(f"Joint {count+1}: Position and Velocity", fontsize=16)
            ax1.grid(True)
            break
    legend_ax = fig.add_subplot(gs[6, 0:6])  # spans entire bottom row
    legend_ax.axis("off")  # Hide axes

    # Define custom handles for the legend
    custom_lines = [
        Line2D([0], [0], color="red", lw=2, label="Position"),
        Line2D([0], [0], color="blue", lw=2, label="Velocity"),
        Line2D([0], [0], color="red", linestyle="--", lw=2, label="Position Min"),
        Line2D([0], [0], color="green", linestyle="--", lw=2, label="Position Max"),
        Line2D([0], [0], color="black", linestyle="--", lw=2, label="Velocity Min"),
        Line2D([0], [0], color="blue", linestyle="--", lw=2, label="Velocity Max"),
    ]
    legend_ax.legend(
        handles=custom_lines,
        loc="center",
        ncol=3,
        fontsize=16,
        frameon=False
    )
    plt.show()


    x_init = cat_x_init[0]
    time = np.arange(0.0, cat_x_init.shape[0] * dt, dt)
    positions = np.array([x_init[0], x_init[1], x_init[2]])
    quaternions = np.array(
        [float(x_init[3]), float(x_init[4]), float(x_init[5]), float(x_init[6])]
    )
    #
    ## Extract position and quaternion for target
    target_pos = np.array([float(x_target[0]), float(x_target[1]), float(x_target[2])])
    target_quat = np.array(
        [float(x_target[3]), float(x_target[4]), float(x_target[5]), float(x_target[6])]
    )
    #
    ## ----------------------
    ## Figure 1: Position and Orientation
    ## ----------------------
    ## Time axis
    # time_steps = np.arange(len(x_init)) * dt
    fig, (ax_pos, ax_ori) = plt.subplots(1, 2, figsize=(14, 6))
    #
    ## Position Plot
    ax_pos.plot(time, cat_x_init[:, 0], label="X", linewidth=2.5)
    ax_pos.plot(time, cat_x_init[:, 1], label="Y", linewidth=2.5)
    ax_pos.plot(time, cat_x_init[:, 2], label="Z", linewidth=2.5)
    ax_pos.axhline(
        y=target_pos[0], color="r", linestyle="--", linewidth=2, label="Target X"
    )
    ax_pos.axhline(
        y=target_pos[1], color="g", linestyle="--", linewidth=2, label="Target Y"
    )
    ax_pos.axhline(
        y=target_pos[2], color="b", linestyle="--", linewidth=2, label="Target Z"
    )
    ax_pos.set_title("Position Over Time", fontsize=16)
    ax_pos.set_xlabel("Time [s]", fontsize=14)
    ax_pos.set_ylabel("Position [m]", fontsize=14)
    ax_pos.tick_params(axis="both", which="major", labelsize=12)
    ax_pos.legend(fontsize=10)
    #
    ## Orientation (Quaternion) Plot
    labels = ["q_x", "q_y", "q_z", "q_w"]
    colors = ["tab:orange", "tab:green", "tab:purple", "tab:brown"]
    ax_ori.plot(time, cat_x_init[:, 3], label="X", linewidth=2.5)
    ax_ori.plot(time, cat_x_init[:, 4], label="Y", linewidth=2.5)
    ax_ori.plot(time, cat_x_init[:, 5], label="Z", linewidth=2.5)
    ax_ori.plot(time, cat_x_init[:, 6], label="X", linewidth=2.5)

    ax_ori.axhline(
        y=target_quat[0], color="r", linestyle="--", linewidth=2, label="Target X"
    )
    ax_ori.axhline(
        y=target_quat[1], color="g", linestyle="--", linewidth=2, label="Target Y"
    )
    ax_ori.axhline(
        y=target_quat[2], color="b", linestyle="--", linewidth=2, label="Target Z"
    )
    ax_ori.axhline(
        y=target_quat[3], color="y", linestyle="--", linewidth=2, label="Target W"
    )

    ax_ori.set_title("Orientation (Quaternion)", fontsize=16)
    ax_ori.set_xlabel("Time [s]", fontsize=14)
    ax_ori.set_ylabel("Quaternion Value", fontsize=14)
    ax_ori.tick_params(axis="both", which="major", labelsize=12)
    ax_ori.legend(fontsize=10)

    plt.tight_layout()
    plt.show()
    
    inputs_array = np.array(cat_controls)  # Shape: (N, 14)
    time_inputs = np.linspace(0, len(inputs_array) * dt, len(inputs_array))
    
    fig4, axs_input = plt.subplots(7, 2, figsize=(12, 18))
    fig4.suptitle("Control Inputs (Joint Commands)", fontsize=16)
    
    for i in range(7):
       axs_input[i, 0].plot(
           time_inputs, inputs_array[:, i], label=f"Left Joint {i+1}", linewidth=2
       )
       axs_input[i, 0].set_title(f"Left Joint {i+1}")
       axs_input[i, 0].set_xlabel("Time [s]")
       axs_input[i, 0].set_ylabel("Input")
       axs_input[i, 0].grid()
       axs_input[i, 0].legend()
    
       axs_input[i, 1].plot(
           time_inputs, inputs_array[:, i + 7], label=f"Right Joint {i+1}", linewidth=2
       )
       axs_input[i, 1].set_title(f"Right Joint {i+1}")
       axs_input[i, 1].set_xlabel("Time [s]")
       axs_input[i, 1].set_ylabel("Input")
       axs_input[i, 1].grid()
       axs_input[i, 1].legend()
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    
    # ----------------------
    # Figure 2: 3D Trajectory
    # ----------------------
    fig2 = plt.figure(figsize=(10, 8))
    ax3d = fig2.add_subplot(111, projection="3d")

    ax3d.plot(
        cat_x_init[:, 0],
        cat_x_init[:, 1],
        cat_x_init[:, 2],
        label="Trajectory",
        linewidth=2,
        color="black",
    )
    ax3d.scatter(
        positions[0],
        positions[1],
        positions[2],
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
    ax3d.axes.set_xlim3d(left=-0.5, right=0.5) 
    ax3d.axes.set_ylim3d(bottom=-0.4, top=0.4) 
    ax3d.axes.set_zlim3d(bottom=0.2, top=0.8) 
    ax3d.tick_params(axis="both", which="major", labelsize=12)
    ax3d.legend(fontsize=12)

    plt.tight_layout()
    plt.show()

    ## Compute the index and value of the worst (maximum) cycle time
    worst_idx = np.argmax(mpc_cycles)
    worst_time = mpc_cycles[worst_idx]
    #
    ## Figure 3: MPC Cycle Times Bar Plot
    fig3, ax_bar = plt.subplots(figsize=(10, 5))
    bars = ax_bar.bar(range(len(mpc_cycles)), mpc_cycles, color="skyblue")

    # Highlight the worst cycle time
    bars[worst_idx].set_color("red")
    ax_bar.annotate(
        f"Worst: {worst_time:.3f}s",
        xy=(worst_idx, worst_time),
        xytext=(worst_idx, worst_time + 0.01),
        ha="center",
        fontsize=12,
        color="red",
        arrowprops=dict(facecolor="red", shrink=0.05),
    )

    # Labels and formatting
    ax_bar.set_title("MPC Cycle Times per Iteration", fontsize=16)
    ax_bar.set_xlabel("Iteration", fontsize=14)
    ax_bar.set_ylabel("Time [s]", fontsize=14)
    ax_bar.tick_params(axis="both", which="major", labelsize=12)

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

    # generate robot dyanamics and mpc parameters
    mpc_iter = 0
    solved = 0
    mpc_cycles = []
    sim_time = 20
    prediction_horizon = 5
    dt = 0.04
    dual_mpc_solver = generate_new_solver(
        False, prediction_horizon, dt=dt, end_cost=False,adaptive_end_cost=True
    )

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
        ]
    )

    Q0 = ca.repmat(q_init, 1, prediction_horizon + 1)
    u0 = ca.DM.zeros((nu, prediction_horizon))

    # target consitions
    obj_init_pose = franka_left.get_obj_pose(q_init[0:7])
    print(obj_init_pose)
    obj_init_vel = ca.DM([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    theta_euler = [0.0, 0.0, 0.0]
    x_quat_target = sc.Rotation.from_euler("xyz", theta_euler, degrees=True).as_quat()
    x_pose_target = ca.DM(
        [
            -0.3, 0.0, 0.3,
            x_quat_target[0],
            x_quat_target[1],
            x_quat_target[2],
            x_quat_target[3],
        ]
    )
    x_vel_target = ca.DM([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    print(x_pose_target)
    # plotting things
    cat_states = DM2Arr(Q0)
    cat_controls = DM2Arr(u0[:, 0]).reshape(1, -1)
    cat_x_init = [obj_init_pose]

    tolerance = 1*1e-3
    main_loop = time()

    # plotting 2d arrays
    rows, cols = mpc_iter + 1, franka_left.nq
    positions_l_arr = np.array(q_init[0:7].T)
    positions_r_arr = np.array(q_init[7:14].T)
    velocities_l_arr = np.zeros((rows, cols), dtype=float)
    velocities_r_arr = np.zeros((rows, cols), dtype=float)
    Q_0_list = []
    x_init_list = []
    x_init_arr = np.array(obj_init_pose.T)
    print(x_init_arr.shape)
    while ((ca.norm_2(obj_init_pose[0:3] - x_pose_target[0:3]) > tolerance) and (
        mpc_iter * dt < sim_time
    )):

        t1 = time()

        args["p"] = ca.vertcat(x_pose_target, x_vel_target, q_init)
        print(Q0)
        args["x0"] = ca.vertcat(
            ca.reshape(Q0, nx * (prediction_horizon + 1), 1),
            ca.reshape(u0, nu * prediction_horizon, 1),
        )
        t_build = time()
        sol = dual_mpc_solver(
            x0=args["x0"],
            lbx=args["lbx"],
            ubx=args["ubx"],
            lbg=args["lbg"],
            ubg=args["ubg"],
            p=args["p"],
        )
        status = dual_mpc_solver.stats()
        t_solve = time()
        u = ca.reshape(
            sol["x"][nx * (prediction_horizon + 1) :], nu, prediction_horizon
        )

        Q0 = ca.reshape(
            sol["x"][: nx * (prediction_horizon + 1)], nx, prediction_horizon + 1
        )

        if status["return_status"] == "Solve_Succeeded":

            solved = solved + 1

            Q_0_list.append(Q0[:, 0 : prediction_horizon])
            cat_controls = np.vstack((cat_controls, DM2Arr(u[:, 0]).reshape(1, -1)))
            # q_init = Q0[:, 3]
            # q_init = robot_dynamics_model(Q0[:,0],u[:,0],14,0.1)

            t2 = time()
            mpc_cycles.append(t2 - t1)
            q_init = Q0[:, prediction_horizon - 1]
            print("Q0: ", Q0)
            print("q_init: ",q_init)
            Q0 = ca.horzcat(Q0[:, 1:], ca.reshape(Q0[:, -1], -1, 1))
            u0 = ca.horzcat(
                u[:, 1:],  # Slice from 2nd to last column
                ca.reshape(u[:, -1], -1, 1),  # Last column reshaped to (n_u, 1)
            )

            for i in range(prediction_horizon - 1):
                x_init_arr = np.vstack(
                    [
                        x_init_arr,
                        np.array(
                            franka_left.get_obj_pose(Q0[:, i][0:7].T)
                            .full()
                            .reshape(1, -1)
                        ),
                    ]
                )

            print(x_init_arr.shape)
            obj_init_pose = franka_left.get_obj_pose(Q0[:, prediction_horizon - 1][0:7])
            # print("obj pose 1 : ", franka_left.get_obj_pose(Q0[:, 0][0:7]))
            print("obj pose  : ", obj_init_pose)

            # print("obj pose 3 : ", franka_left.get_obj_pose(Q0[:, 2][0:7]))

            # print(obj_init_pose)
            eef_quat = sc.Rotation(obj_init_pose[3:7]).as_quat()
            eef_target_quat = sc.Rotation(x_pose_target[3:7]).as_quat()
            mult = (
                eef_quat[0] * eef_target_quat[0]
                + eef_quat[1] * eef_target_quat[1]
                + eef_quat[2] * eef_target_quat[2]
                + eef_quat[3] * eef_target_quat[3]
            )
            eef_theta = 2 * ca.acos(mult)
            # print(eef_theta)
            # cat_x_init.append(obj_init_pose)

            t_post = time()

            print(
                f"build {t_build - t1:.3f}s  solve {t_solve-t_build:.3f}s  "
                f"post {t_post - t_solve:.3f}s"
            )

            mpc_iter = mpc_iter + 1

        else:
            break

    main_loop_time = time()
    main_loop_time = main_loop_time - main_loop
    final_error = ca.norm_2(obj_init_pose - x_pose_target)
    print("final_error: ", final_error)
    print("main_loop_time: ", main_loop_time)
    print("total_iterations: ", mpc_iter)
    # print(len(cat_states))
    print(x_init_list)
    for i in range(mpc_iter):
        positions_l_arr = np.vstack(
            [positions_l_arr, [q for q in np.array(Q_0_list[i][:7, :].T)]]
        )
        positions_r_arr = np.vstack(
            [positions_r_arr, [q for q in np.array(Q_0_list[i][7:14, :].T)]]
        )
        velocities_l_arr = np.vstack(
            [velocities_l_arr, [q for q in np.array(Q_0_list[i][14:21, :].T)]]
        )
        velocities_r_arr = np.vstack(
            [velocities_r_arr, [q for q in np.array(Q_0_list[i][21:28, :].T)]]
        )

    print(positions_l_arr.shape)
    plot_trajectory(
        positions_l_arr,
        positions_r_arr,
        velocities_l_arr,
        velocities_r_arr,
        cat_controls,
        x_init_arr,
        x_pose_target,
    )
    # visualize_trajectory(cat_states)
