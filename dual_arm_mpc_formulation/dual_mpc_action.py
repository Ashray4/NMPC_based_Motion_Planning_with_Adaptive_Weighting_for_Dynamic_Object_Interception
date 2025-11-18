import time  # keep module import (used nowhere directly)
from time import time  # existing timing function used throughout
import time as pytime  # NEW: alias module so we can sleep without clobbering 'time()'

import casadi as ca
import spatial_casadi as sc

import sys
import os
import inspect
from dual_mpc_closed_loop_interfaces.action import MpcClosedLoop
from dual_arm_mpc_formulation.solvers.casadi_solver.dual_mpc_solver import (
    generate_new_solver,
)

import threading

import rclpy
from rclpy.action import ActionServer
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.action import ActionServer, CancelResponse, GoalResponse

from sensor_msgs.msg import JointState
from control_msgs.msg import MultiDOFCommand
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from geometry_msgs.msg import PoseStamped, Point, Quaternion
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from dual_arm_mpc_formulation.solvers.casadi_solver.util import (
    generate_robot_kinematics,
)
from dual_arm_mpc_formulation.solvers import compile_solvers


# To:Do change to general action and parameterize with robot description and urdf
class DualMPCActionServer(Node):

    def __init__(self):
        super().__init__("DualMPC_action_server")

        # parameters for the node
        self.declare_parameter("prediction_horizon", 3)
        self.declare_parameter("simulation_steps", 30)
        self.declare_parameter("dt", 0.04)
        self.declare_parameter("m_arm_id_l", "left")
        self.declare_parameter("m_arm_id_r", "right")
        self.declare_parameter("n_dof", 7)
        self.declare_parameter("compile_new", False)

        self.m_arm_id_l = (
            self.get_parameter("m_arm_id_l").get_parameter_value().string_value
        )
        self.m_arm_id_r = (
            self.get_parameter("m_arm_id_r").get_parameter_value().string_value
        )
        self.ndof = self.get_parameter("n_dof").get_parameter_value().integer_value

        self.prediction_horizon = (
            self.get_parameter("prediction_horizon").get_parameter_value().integer_value
        )
        self.dt = self.get_parameter("dt").get_parameter_value().double_value
        self.simulation_steps = (
            self.get_parameter("simulation_steps").get_parameter_value().integer_value
        )
        self.compile_me = (
            self.get_parameter("compile_new").get_parameter_value().bool_value
        )
        # ros2 actions,subs and publishers

        action_cb_group = MutuallyExclusiveCallbackGroup()

        self._action_server = ActionServer(
            self,
            MpcClosedLoop,
            "dual_mpc/dual_mpc_planner",
            self.execute_callback,
            callback_group=action_cb_group,
            goal_callback=self.goal_response_callback,
            handle_accepted_callback=self.goal_accepted_callback,
        )
        self.mpc_feedback = MpcClosedLoop.Feedback()
        self.mpc_result = MpcClosedLoop.Result()
        self.mpc_feedback.success_state = True
        self.mpc_result.final_state = "The target object pose was successfully reached"

        self.traj_command_1 = JointTrajectory()
        self.right_command_1 = JointTrajectory()
        self._traj_command_publisher = self.create_publisher(
            JointTrajectory, "/mpc_trajectory", 10
        )

        # generate robot dyanamics and mpc parameters
        self.mpc_iter = 0
        self.solved = 0
        self.mpc_cycles = []
        self.sim_time = 10

        self.opts = {
            "ipopt": {
                "max_iter": 100,
                "print_level": 0,
                "acceptable_tol": 1e-6,
                "acceptable_obj_change_tol": 1e-6,
                "linear_solver": "mumps",
            },
            "print_time": 1,
        }

        self.sent_positions = []
        self.sent_velocities = []
        self.points_list_l = []
        self.points_list_r = []

        self.home_pos = ca.DM(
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

        self.joint_state_sub = False
        # setup joint states and subscribers
        self.joint_position_l = ca.DM(
            [0, -0.7853981633974483, 0, -2.356194490192345, 0, 1.5707963267948966, 0.7853981633974483]
        )
        self.joint_position_r = ca.DM(
            [0, -0.7853981633974483, 0, -2.356194490192345, 0, 1.5707963267948966, 0.7853981633974483]
        )
        self.joint_velocity_l = ca.DM.zeros(1, 7)
        self.joint_velocity_r = ca.DM.zeros(1, 7)
        self.joint_names_l = []
        self.joint_names_r = []
        self.assign_joint_names()

        joint_state_sub_cb_group = MutuallyExclusiveCallbackGroup()
        #self.joint_states_subscription = self.create_subscription(
        #    JointState,
        #    "/joint_states",
        #    self.listener_callback,
        #    10,
        #    callback_group=joint_state_sub_cb_group,
        #)

        script_directory = os.path.dirname(
            os.path.abspath(inspect.getfile(inspect.currentframe()))
        )
        self.parent_directory = os.path.dirname(script_directory)

        self.args = assign_limits(
            28,
            self.prediction_horizon,
            14,
        )
        frankal_base_position = [0.0, -0.58, 0.0, 0, 0, 1.57]
        tip = "fr3_hand"
        self.franka_left = generate_robot_kinematics.RobotProperties(
            frankal_base_position, "franka_left", tip, True
        )
        self.obj_init_pose = self.franka_left.get_obj_pose(self.home_pos[0:7])
        self.u0 = ca.DM.zeros((14, self.prediction_horizon))

        if self.compile_me:
            compile_solvers()

        self.dual_mpc_solver_end = generate_new_solver(False, self.prediction_horizon, dt=self.dt, end_cost=True,adaptive_end_cost=False)
        
        self.dual_mpc_solver_end_adaptive = generate_new_solver(False, self.prediction_horizon, dt=self.dt, end_cost=False,adaptive_end_cost=True)

        self.dual_mpc_solver = generate_new_solver(False, self.prediction_horizon, dt=self.dt, end_cost=False)

        self.dual_mpc_solver_joint_state = generate_new_solver(False, self.prediction_horizon, dt=self.dt, end_cost=False, joint_state=True)

        self.joint_vel_l = ca.DM([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.joint_vel_r = ca.DM([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    

        # utility
        self.x_lim = 0.55
        self.y_lim = 0.15
        self.z_lim_upper = 0.85
        self.z_lim_lower = 0.25
        self.angle_tolerance_x = 15
        self.angle_tolerance_y = 60
        self.angle_tolerance_z = 10

        print(
            "Ready to accept goals, the valid target poses is between '\n'x:[",
            -self.x_lim,
            ",",
            self.x_lim,
            "],'\n' y:[",
            -self.y_lim,
            ",",
            self.y_lim,
            "],'\n' z:[",
            self.z_lim_lower,
            ",",
            self.z_lim_upper,
            "] '\n' and  angles(Euler)",
            "\n x:[",
            -self.angle_tolerance_x,
            ",",
            self.angle_tolerance_x,
            "], '\n' y:[",
            -self.angle_tolerance_y,
            ",",
            self.angle_tolerance_y,
            "], '\n' z:[",
            -self.angle_tolerance_z,
            ",",
            self.angle_tolerance_z,
            "]",
        )

    def goal_response_callback(self, goal_request):
        print(
            "Recieived goal with target_pose: ", list(goal_request.target_object_pose)
        )
        goal_validity = self.check_goal_tolerances(
            list(goal_request.target_object_pose)
        )

        if goal_validity:
            return GoalResponse.ACCEPT
        else:
            print("Goal rejected because of limit violations")
            return GoalResponse.REJECT

    def goal_accepted_callback(self, goal_handle):

        # target consitions
        self.x_pose_target = ca.DM([list(goal_handle.request.target_object_pose)]).T
        self.x_vel_target = ca.DM([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.final_error = float(goal_handle.request.final_error)
        self.skill_mode = int(goal_handle.request.skill_mode)
        print("Goal accepted")
        threading.Thread(
            target=goal_handle.execute,  # will call self.execute_callback()
            daemon=True,  # thread exits with the process
            name="dual_mpc_solver_thread",
        ).start()

    def execute_callback(self, goal_handle):

        self.get_logger().info("Executing goal...")

        nx = 28
        nu = 14
        points_test = []
        q_init = self.home_pos
        obj_init_pose = self.franka_left.get_obj_pose(q_init[0:7])
        current_time = 0.0
        if self.skill_mode == 0:
            dual_mpc_solver = self.dual_mpc_solver_end
        elif self.skill_mode == 1:
            dual_mpc_solver = self.dual_mpc_solver
        elif self.skill_mode == 2:
            dual_mpc_solver = self.dual_mpc_solver_end_adaptive
        else:
            dual_mpc_solver = self.dual_mpc_solver_joint_state
        self.mpc_iter = 0
        dt = 0.04
        sim_time = 10
        main_loop = time()

        Q0 = ca.repmat(self.home_pos, 1, self.prediction_horizon + 1)
        while (
            ca.norm_2(obj_init_pose[0:3] - self.x_pose_target[0:3]) > self.final_error
        ) and (self.mpc_iter * dt < sim_time):
            iter_start = time()  # NEW: iteration start time stamp

            t0 = time()
            if self.mpc_feedback.success_state:
                self.args["p"] = ca.vertcat(
                    self.x_pose_target, self.x_vel_target, q_init
                )

                self.args["x0"] = ca.vertcat(
                    ca.reshape(Q0, nx * (self.prediction_horizon + 1), 1),
                    ca.reshape(self.u0, nu * self.prediction_horizon, 1),
                )

                t_build = time()
                sol = dual_mpc_solver(
                    x0=self.args["x0"],
                    lbx=self.args["lbx"],
                    ubx=self.args["ubx"],
                    lbg=self.args["lbg"],
                    ubg=self.args["ubg"],
                    p=self.args["p"],
                )
                t_solve = time()
                self.status = dual_mpc_solver.stats()
                self.mpc_feedback.current_state = self.status["return_status"]
                self.mpc_feedback.success_state = True

                u = ca.reshape(
                    sol["x"][nx * (self.prediction_horizon + 1) :], nu, self.prediction_horizon
                )
                Q0 = ca.reshape(
                    sol["x"][: nx * (self.prediction_horizon + 1)],
                    nx,
                    self.prediction_horizon + 1,
                )

                if self.status["return_status"] == "Solve_Succeeded":

                    # Store points exactly as before (UNCHANGED)
                    for i in range(self.prediction_horizon - 1):
                        pointl = JointTrajectoryPoint()
                        pointr = JointTrajectoryPoint()
                        pointl.positions = [
                            float(Q0[:, i][0]),
                            float(Q0[:, i][1]),
                            float(Q0[:, i][2]),
                            float(Q0[:, i][3]),
                            float(Q0[:, i][4]),
                            float(Q0[:, i][5]),
                            float(Q0[:, i][6]),
                        ]
                        pointl.velocities = [
                            float(Q0[:, i][14]),
                            float(Q0[:, i][15]),
                            float(Q0[:, i][16]),
                            float(Q0[:, i][17]),
                            float(Q0[:, i][18]),
                            float(Q0[:, i][19]),
                            float(Q0[:, i][20]),
                        ]
                        pointr.positions = [
                            float(Q0[:, i][7]),
                            float(Q0[:, i][8]),
                            float(Q0[:, i][9]),
                            float(Q0[:, i][10]),
                            float(Q0[:, i][11]),
                            float(Q0[:, i][12]),
                            float(Q0[:, i][13]),
                        ]
                        pointr.velocities = [
                            float(Q0[:, i][21]),
                            float(Q0[:, i][22]),
                            float(Q0[:, i][23]),
                            float(Q0[:, i][24]),
                            float(Q0[:, i][25]),
                            float(Q0[:, i][26]),
                            float(Q0[:, i][27]),
                        ]
                        pointl.time_from_start = Duration(seconds=current_time).to_msg()
                        pointr.time_from_start = Duration(seconds=current_time).to_msg()
                        self.points_list_l.append(pointl)
                        self.points_list_r.append(pointr)
                        current_time = current_time + self.dt
                        points_test.append(pointl.positions[0])
                        #print("pointr: ", pointr.positions)
                    self.points_list_l = self.points_list_l + self.points_list_r
                    self.traj_command_1.points = self.points_list_l
                    self._traj_command_publisher.publish(self.traj_command_1)

                    self.available = True

                    q_init = Q0[:, self.prediction_horizon - 1]
                    obj_init_pose = self.franka_left.get_obj_pose(q_init[0:7])

                    Q0 = ca.horzcat(
                        Q0[:, 1:], ca.reshape(Q0[:, -1], -1, 1)
                    )
                    
                    self.u0 = ca.horzcat(
                        u[:, 1:],  # Slice from 2nd to last column
                        ca.reshape(u[:, -1], -1, 1),  # Last column reshaped to (n_u, 1)
                    )

                    
                    self.mpc_feedback.object_position = [
                        float(self.obj_init_pose[0]),
                        float(self.obj_init_pose[1]),
                        float(self.obj_init_pose[2]),
                        float(self.obj_init_pose[3]),
                        float(self.obj_init_pose[4]),
                        float(self.obj_init_pose[5]),
                        float(self.obj_init_pose[6]),
                    ]
                    
                    self.mpc_iter = self.mpc_iter + 1
                    goal_handle.publish_feedback(self.mpc_feedback)
                    self.home_pos = q_init
                    t_post = time()

                    print(
                        f"build {t_build - t0:.3f}s  solve {t_solve-t_build:.3f}s  "
                        f"post {t_post - t_solve:.3f}s"
                    )

                    print(self.mpc_iter)
                    self.points_list_l.clear()
                    self.points_list_r.clear()

                else:
                    self.mpc_feedback.success_state = False
            else:
                self.mpc_feedback.success_state = False
                self.mpc_result.final_state = (
                    "There was an error while solving. casadi Solver failed with: "
                    + self.status["return_status"]
                )
                break

            # # === Enforce 60 ms MPC loop period (no other logic changed) ===
            # elapsed = time() - iter_start
            # remain = self.mpc_update_period - elapsed
            # if remain > 0.0:
            #     pytime.sleep(remain)  # sleep the remainder of the 60 ms slot
        print("points_test: ", points_test)
        main_loop_time = time()
        main_loop_time = main_loop_time - main_loop
        final_error = ca.norm_2(self.obj_init_pose - self.x_pose_target)
        print("final_error: ", final_error)
        print("total iterations", self.mpc_iter)
        print("main_loop_time: ", main_loop_time)
        self.obj_init_pose = self.franka_left.get_obj_pose(self.joint_position_l)
        self.mpc_result.final_error.append(
            float(ca.norm_2(self.obj_init_pose[0:3] - self.x_pose_target[0:3]))
        )
        self.mpc_result.final_object_position = [
            float(self.obj_init_pose[0]),
            float(self.obj_init_pose[1]),
            float(self.obj_init_pose[2]),
            float(self.obj_init_pose[3]),
            float(self.obj_init_pose[4]),
            float(self.obj_init_pose[5]),
            float(self.obj_init_pose[6]),
        ]

        goal_handle.succeed()
        return self.mpc_result

    def assign_joint_names(self):
        for i in range(self.ndof):
            self.joint_names_l.append(self.m_arm_id_l + "_joint" + str(i + 1))
            self.joint_names_r.append(self.m_arm_id_r + "_joint" + str(i + 1))

    def check_goal_tolerances(self, target_obj_pose):
        success_pos = True
        success_orient = True
        # check position
        if not (
            -self.x_lim <= target_obj_pose[0] <= self.x_lim
            and -self.y_lim <= target_obj_pose[1] <= self.y_lim
            and self.z_lim_lower <= target_obj_pose[2] <= self.z_lim_upper
        ):
            success_pos = False

        orientation = sc.Rotation.from_quat(target_obj_pose[3:7]).as_euler(
            "XYZ", degrees=True
        )
        if not (
            -self.angle_tolerance_x <= orientation[0] <= self.angle_tolerance_x
            and -self.angle_tolerance_y <= orientation[1] <= self.angle_tolerance_y
            and -self.angle_tolerance_z <= orientation[2] <= self.angle_tolerance_z
        ):
            success_orient = False
        return success_orient and success_pos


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
    lbx[14 : nx * (prediction_horizon + 1) : nx] = -1.9750
    lbx[15 : nx * (prediction_horizon + 1) : nx] = -1.9750
    lbx[16 : nx * (prediction_horizon + 1) : nx] = -1.9750
    lbx[17 : nx * (prediction_horizon + 1) : nx] = -1.9750
    lbx[18 : nx * (prediction_horizon + 1) : nx] = -2.4100
    lbx[19 : nx * (prediction_horizon + 1) : nx] = -2.4100
    lbx[20 : nx * (prediction_horizon + 1) : nx] = -2.4100
    lbx[21 : nx * (prediction_horizon + 1) : nx] = -1.9750
    lbx[22 : nx * (prediction_horizon + 1) : nx] = -1.9750
    lbx[23 : nx * (prediction_horizon + 1) : nx] = -1.9750
    lbx[24 : nx * (prediction_horizon + 1) : nx] = -1.9750
    lbx[25 : nx * (prediction_horizon + 1) : nx] = -2.4100
    lbx[26 : nx * (prediction_horizon + 1) : nx] = -2.4100
    lbx[27 : nx * (prediction_horizon + 1) : nx] = -2.4100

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
    ubx[14 : nx * (prediction_horizon + 1) : nx] = 1.9750
    ubx[15 : nx * (prediction_horizon + 1) : nx] = 1.9750
    ubx[16 : nx * (prediction_horizon + 1) : nx] = 1.9750
    ubx[17 : nx * (prediction_horizon + 1) : nx] = 1.9750
    ubx[18 : nx * (prediction_horizon + 1) : nx] = 2.4100
    ubx[19 : nx * (prediction_horizon + 1) : nx] = 2.4100
    ubx[20 : nx * (prediction_horizon + 1) : nx] = 2.4100
    ubx[21 : nx * (prediction_horizon + 1) : nx] = 1.9750
    ubx[22 : nx * (prediction_horizon + 1) : nx] = 1.9750
    ubx[23 : nx * (prediction_horizon + 1) : nx] = 1.9750
    ubx[24 : nx * (prediction_horizon + 1) : nx] = 1.9750
    ubx[25 : nx * (prediction_horizon + 1) : nx] = 2.4100
    ubx[26 : nx * (prediction_horizon + 1) : nx] = 2.4100
    ubx[27 : nx * (prediction_horizon + 1) : nx] = 2.4100

    # upper bounds for joints inputs
    ubx[
        nx * (prediction_horizon + 1) : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 13
    ubx[
        nx * (prediction_horizon + 1)
        + 1 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 6.5
    ubx[
        nx * (prediction_horizon + 1)
        + 2 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 8
    ubx[
        nx * (prediction_horizon + 1)
        + 3 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 10.5
    ubx[
        nx * (prediction_horizon + 1)
        + 4 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 13
    ubx[
        nx * (prediction_horizon + 1)
        + 5 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 18
    ubx[
        nx * (prediction_horizon + 1)
        + 6 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 18
    ubx[
        nx * (prediction_horizon + 1)
        + 7 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 13
    ubx[
        nx * (prediction_horizon + 1)
        + 8 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 6.5
    ubx[
        nx * (prediction_horizon + 1)
        + 9 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 8
    ubx[
        nx * (prediction_horizon + 1)
        + 10 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 10.5
    ubx[
        nx * (prediction_horizon + 1)
        + 11 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 13
    ubx[
        nx * (prediction_horizon + 1)
        + 12 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 18
    ubx[
        nx * (prediction_horizon + 1)
        + 13 : nx * (prediction_horizon + 1)
        + (nu * prediction_horizon) : nu
    ] = 18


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


def robot_dynamics_model(states, inputs, ndof, dt):

    st_p = states[0:ndof]
    st_vel = states[ndof : 2 * ndof]

    # state update functions
    q_k = st_p + st_vel * dt + 0.5 * inputs * (dt * dt)
    q_dot_k = st_vel + inputs * dt

    RHS = ca.vertcat(ca.horzcat(q_k), ca.horzcat(q_dot_k))

    return RHS


def main(args=None):
    rclpy.init(args=args)

    node = DualMPCActionServer()

    # ---- OLD ----
    # executor = MultiThreadedExecutor()

    # ---- NEW ----
    executor = MultiThreadedExecutor()

    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
