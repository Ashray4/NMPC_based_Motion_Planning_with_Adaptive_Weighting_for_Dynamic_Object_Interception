import rclpy
import casadi as ca
import optas
import spatial_casadi as sc
import os
import inspect

from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.service import Service

from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory,JointTrajectoryPoint

from dual_mpc_closed_loop_interfaces.action import MpcClosedLoop
from std_srvs.srv import Trigger

import matplotlib.pyplot as plt
import numpy as np




class PlotParamClient(Node):

    def __init__(self):
        super().__init__("plot_param_client")

        self.declare_parameter("m_arm_id_l", "left")
        self.declare_parameter("m_arm_id_r", "right")
        self.declare_parameter("n_dof", 7)
        self.declare_parameter(
            "home_pose", [0.000462613, 2.41684e-06, 0.590204, 0.0, 0.0, 0.0, 1.0]
        )
        self.m_arm_id_l = (
            self.get_parameter("m_arm_id_l").get_parameter_value().string_value
        )
        self.m_arm_id_r = (
            self.get_parameter("m_arm_id_r").get_parameter_value().string_value
        )
        self.ndof = self.get_parameter("n_dof").get_parameter_value().integer_value
        self.home_pos = (
            self.get_parameter("home_pose").get_parameter_value().double_array_value
        )

        script_directory = os.path.dirname(
            os.path.abspath(inspect.getfile(inspect.currentframe()))
        )
        self.parent_directory = os.path.dirname(script_directory)
        print(self.parent_directory)
        urdf_filename = (
            self.parent_directory
            + "/dual_arm_mpc_formulation/dual_arm_mpc_formulation/solvers/casadi_solver/util/urdf/franka_fr3.urdf"
        )

        franka_left = optas.RobotModel(
            urdf_filename=urdf_filename, name="robot", time_derivs=[0]
        )
        franka_right = optas.RobotModel(
            urdf_filename=urdf_filename, name="robot", time_derivs=[0]
        )

        frankal_base_position = [0.0, -0.58, 0.0, 0, 0, 1.57]
        frankar_base_position = [0.0, 0.58, 0.0, 0, 0, -1.57]

        franka_left.add_base_frame(
            "global_world", frankal_base_position[:3], frankal_base_position[3:6]
        )
        franka_right.add_base_frame(
            "global_world", frankar_base_position[:3], frankar_base_position[3:6]
        )

        tip_left = "fr3_hand"
        tip_right = "fr3_hand"

        self.f_kin_l = franka_left.get_global_link_transform_function(tip_left)
        self.f_kin_r = franka_right.get_global_link_transform_function(tip_left)

        self.joint_state_l = ca.DM.zeros(1, 7)
        self.joint_state_r = ca.DM.zeros(1, 7)
        self.joint_names_l = []
        self.joint_names_r = []
        self.obj_trans_l = ca.DM(
            [
                [0.000796327, 1, 0.0, 0.273109],
                [1, -0.000796327, 0.0, -0.00046187],
                [0.0, 0.0, -1, 0.0],
                [0.0, 0, 0.0, 1],
            ]
        )
        self.assign_joint_names()

        self.subscription = self.create_subscription(
            JointState, "/joint_states", self.listener_callback, 10
        )

        self.mpc_trajectory = self.create_subscription(
            JointTrajectory, "/mpc_trajectory", self.mpc_callback, 10
        )
        self.subscription  # prevent unused variable warning
        self._action_client = ActionClient(
            self, MpcClosedLoop, "/dual_mpc/dual_mpc_planner"
        )
        self.home_pos_srv = self.create_service(
            Trigger, "home_pos", self.home_pos_callback
        )
        self.timer = self.create_timer(0.1, self.goal_send_callback)
        self.send_goal_flag = True
        self.home_pos_flag = False
        self.planned_obj_position = []
        self.tracked_obj_position = []
        self.feedback_rec = False
        self.norm_eefs_l = []
        self.result_rec = False

    # mpc gives points pid tracks
    def home_pos_callback(self, request, response):
        self.send_goal_flag = True
        self.home_pos_flag = True
        response.success = self.send_goal_flag
        response.message = "SENDING GOAL TO HOME POSE"

        return response

    def mpc_callback(self,msg):
                
        eef_init_l = self.f_kin_l(self.joint_state_l)
        eef_init_r = self.f_kin_r(self.joint_state_r)
        
        self.norm_eefs_l.append(ca.sqrt(ca.sumsqr(eef_init_r - eef_init_l)))
        self.obj_trans = ca.mtimes(eef_init_l, self.obj_trans_l)
        obj_trans = ca.mtimes(eef_init_l, self.obj_trans_l)
        self.tracked_obj_position.append(obj_trans[:3, 3])
        print(obj_trans)
        #if self.result_rec and ca.norm_2(obj_trans[:3,3] - self.target_object_pose) < 1e-4:
        #    self.plot_trajectory()
        #    self.result_rec = False
        #    self.planned_obj_position.clear()
        #    self.tracked_obj_position.clear()

    def goal_send_callback(self):
        
        skill_mode = 2
        final_error = 1 * 1e-4 
        if self.send_goal_flag:
            if self.home_pos_flag:
                self.target_object_pose = self.home_pos
                skill_mode = 3
                final_error = 1 * 1e-3
            else:
                theta_euler = [0.0, 20.0, 0.0]
                x_quat_target = sc.Rotation.from_euler(
                    "xyz", theta_euler, degrees=True
                ).as_quat()
                #0.3,0.0,0.3 in x direction and z direction
                #0.0,0.2,0.6 in y direction at x = 0
                #from home pose find a norm from each target pose and see if it is less than some value, then allow
                #also have hard limits
                x_pose_target = ca.DM(
                    [
                        0.2 , 0.05 , 0.5,
                        x_quat_target[0],
                        x_quat_target[1],
                        x_quat_target[2],
                        x_quat_target[3],
                    ]
                )
                self.target_object_pose = [float(x) for x in x_pose_target.nonzeros()]
            

            eef_init_l = self.f_kin_l(self.joint_state_l)
            eef_init_r = self.f_kin_r(self.joint_state_r)
            self.norm_eefs_l.append(ca.sqrt(ca.sumsqr(eef_init_r - eef_init_l)))
            obj_trans = ca.mtimes(eef_init_l, self.obj_trans_l)
            self.tracked_obj_position.append(obj_trans[:3, 3])
            self.obj_trans = obj_trans            
            # home_object_position = ca.DM([self.home_pos[0],self.home_pos[1],self.home_pos[2]])
            #self.tracked_obj_position.append(home_object_position)
            
            self.send_goal(self.target_object_pose, final_error,skill_mode)

        self.send_goal_flag = False

    def send_goal(self, target_object_pose, final_error, skill_mode=0):
        goal_msg = MpcClosedLoop.Goal()
        goal_msg.target_object_pose = target_object_pose
        goal_msg.final_error = final_error
        goal_msg.skill_mode = skill_mode
        #print(goal_msg)
        self._action_client.wait_for_server()
        print("sending goal")
        send_goal_future = self._action_client.send_goal_async(
            goal_msg, feedback_callback=self.feedback_callback
        )
        send_goal_future.add_done_callback(self.goal_response_callback)

    def listener_callback(self, msg):
        if self.joint_names_l and self.joint_names_r:
            for i in range(2 * self.ndof):
                for q in range(self.ndof):
                    if msg.name[i] == self.joint_names_l[q]:
                        self.joint_state_l[q] = msg.position[i]
                    if msg.name[i] == self.joint_names_r[q]:
                        self.joint_state_r[q] = msg.position[i]

        #print("joint_state_l : ",self.joint_state_l)
        #print("joint_state_r : ",self.joint_state_r)

    def assign_joint_names(self):
        for i in range(self.ndof):
            self.joint_names_l.append(self.m_arm_id_l + "_joint" + str(i + 1))
            self.joint_names_r.append(self.m_arm_id_r + "_joint" + str(i + 1))

    def feedback_callback(self, feedback_msg):
        self.feedback = feedback_msg.feedback
        self.feedback_rec = True
        self.planned_obj_position.append(self.feedback.object_position)

        #self.get_logger().info(f"Received feedback: {self.feedback}")

    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().info("Goal rejected")
            return

        self.get_logger().info("Goal accepted")
        get_result_future = goal_handle.get_result_async()
        get_result_future.add_done_callback(self.get_result_callback)

    def get_result_callback(self, future):
        self.result = future.result().result
        self.planned_obj_position.append(self.result.final_object_position)
        self.feedback_rec = False
        self.result_rec = True
        self.get_logger().info(f"Result received: {self.result}")

    def plot_trajectory(self):
        # Convert list of 3D positions to NumPy array
        # Convert planned and tracked data to NumPy arrays

        # Convert planned_obj_position (list of 3-element lists) to NumPy array
        planned_data = np.array(self.planned_obj_position)  # shape (N, 3)
        x_plan, y_plan, z_plan = (
            planned_data[:, 0],
            planned_data[:, 1],
            planned_data[:, 2],
        )

        # Convert tracked_obj_position (list of CasADi DM(3,) arrays) to NumPy array
        tracked_data = np.array(
            [np.array(pos).flatten() for pos in self.tracked_obj_position]
        )  # shape (N, 3)
        print(len(self.planned_obj_position))
        print(len(tracked_data))
        print(len(self.tracked_obj_position))
        x_trk, y_trk, z_trk = tracked_data[:, 0], tracked_data[:, 1], tracked_data[:, 2]

        # Target pose coordinates
        target_x = float(self.target_object_pose[0])
        target_y = float(self.target_object_pose[1])
        target_z = float(self.target_object_pose[2])

        # Create a figure with 3D trajectory and 2D component plots
        fig = plt.figure(figsize=(14, 6))

        # --- 3D Trajectory ---
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")

        # Plot planned and tracked trajectories
        ax1.plot(x_plan, y_plan, z_plan, color="blue", label="Planned Trajectory")
        ax1.plot(x_trk, y_trk, z_trk, color="orange", label="Tracked Trajectory")

        # Mark start point (Planned) in red
        ax1.scatter(
            x_plan[0], y_plan[0], z_plan[0], color="red", s=100, label="Start Position"
        )

        # Mark target point in green
        ax1.scatter(
            target_x,
            target_y,
            target_z,
            color="green",
            s=100,
            marker="X",
            label="Target Position",
        )

        ax1.set_xlabel("X")
        ax1.set_ylabel("Y")
        ax1.set_zlabel("Z")
        ax1.set_title("3D Position Trajectory")
        ax1.legend()
        ax1.grid(True)

        # --- X, Y, Z Position Over Time ---
        ax2 = fig.add_subplot(1, 2, 2)
        time_axis = np.arange(len(x_plan)) * 0.033
        time_axis_trk = np.arange(len(x_trk)) * 0.033
        # Plot planned as discrete points
        ax2.scatter(
            time_axis, x_plan, label="Planned X", s=20, marker="o", color="blue"
        )
        ax2.scatter(
            time_axis, y_plan, label="Planned Y", s=20, marker="s", color="orange"
        )
        ax2.scatter(
            time_axis, z_plan, label="Planned Z", s=20, marker="^", color="green"
        )

        # Plot tracked as discrete points (different style)
        ax2.plot(time_axis_trk, x_trk, label="Tracked X", color="black")
        ax2.plot(time_axis_trk, y_trk, label="Tracked Y", color="black")
        ax2.plot(time_axis_trk, z_trk, label="Tracked Z", color="black")

        # Target value lines
        ax2.axhline(
            target_x, color="blue", linestyle="--", linewidth=1, label="Target X"
        )
        ax2.axhline(
            target_y, color="orange", linestyle="--", linewidth=1, label="Target Y"
        )
        ax2.axhline(
            target_z, color="green", linestyle="--", linewidth=1, label="Target Z"
        )

        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Position")
        ax2.set_title("X, Y, Z Position Over Time")
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        # plt.plot(self.norm_eefs_l)
        values = [float(dm[0]) for dm in self.norm_eefs_l]

        # Initial value (dotted line)
        initial_value = values[0]

        time = np.arange(len(values)) * 0.1
        # Plotting
        plt.figure(figsize=(8, 4))
        plt.scatter(time, values, label="Tracked Values", color="blue")
        plt.axhline(
            y=initial_value,
            color="red",
            linestyle=":",
            linewidth=1.5,
            label="Initial Value",
        )

        plt.xlabel("Time Step")
        plt.ylabel("Value")
        plt.title("Tracked Scalar Over Time")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        plt.show()


def main(args=None):
    rclpy.init(args=args)

    plot_param_client = PlotParamClient()
    rclpy.spin(plot_param_client)  # stays alive

    plot_param_client.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
