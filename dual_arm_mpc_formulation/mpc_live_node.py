#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from control_msgs.msg import MultiDOFCommand
from trajectory_msgs.msg import JointTrajectory,JointTrajectoryPoint
from std_srvs.srv import Trigger

import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

import numpy as np
import casadi as ca

import os
import inspect
import sys
import datetime
import pickle

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from dual_arm_mpc_formulation.solvers.casadi_solver.util import (
    generate_robot_kinematics,
)

class DataRecorderNode(Node):
    def __init__(self):
        

        super().__init__("data_recorder")
        
        self.declare_parameter("m_arm_id_l", "mj_left")
        self.declare_parameter("m_arm_id_r", "mj_right")

        # Subscribers
        self.create_subscription(
            JointTrajectory,
            "/mpc_trajectory",
            self.listener_callback,
            10
        )

        self.m_arm_id_l = (
            self.get_parameter("m_arm_id_l").get_parameter_value().string_value
        )
        self.m_arm_id_r = (
            self.get_parameter("m_arm_id_r").get_parameter_value().string_value
        )
        self._left_command_publisher = self.create_publisher(
            MultiDOFCommand, self.m_arm_id_l + "/reference", 10
        )
        self._right_command_publisher = self.create_publisher(
            MultiDOFCommand, self.m_arm_id_r + "/reference", 10
        )
        self.left_command = MultiDOFCommand()
        self.right_command = MultiDOFCommand()

        self._left_points_publisher = self.create_publisher(
            JointTrajectoryPoint, self.m_arm_id_l + "/points", 10
        )
        self._right_points_publisher = self.create_publisher(
            JointTrajectoryPoint, self.m_arm_id_r + "/points", 10
        )

        self.joint_position_l = np.array(
            [0, -0.7853981633974483, 0, -2.356194490192345, 0, 1.5707963267948966, 0.7853981633974483]
        )
        self.joint_position_r = np.array(
            [0, -0.7853981633974483, 0, -2.356194490192345, 0, 1.5707963267948966, 0.7853981633974483]
        )
        self.joint_velocity_l = np.zeros(7)
        self.joint_velocity_r = np.zeros(7)

        self.joint_states_subscription = self.create_subscription(
            JointState,
            "/joint_states",
            self.joint_state_callback,
            10,
        )


        script_directory = os.path.dirname(
        os.path.abspath(inspect.getfile(inspect.currentframe()))
        )
        self.parent_directory = os.path.dirname(script_directory)

        frankal_base_position = [0.0, -0.58, 0.0, 0, 0, 1.57]
        tip = "fr3_hand"
        self.franka_left = generate_robot_kinematics.RobotProperties(
            frankal_base_position, "franka_left", tip, True
        )
        frankar_base_position = [0.0, 0.58, 0.0, 0, 0, -1.57]
        self.franka_right = generate_robot_kinematics.RobotProperties(
            frankar_base_position, "franka_right", tip, True
        )

        self.franka_left.robot_fk()
        update_rate = 0.001

        self.available = True
        self.points_list_l = []
        self.points_list_r = []
        self.count = 0

        self.vel_lp_alpha = 0.2           # 0..1 (smaller = more smoothing); tune if needed
        self._vel_prev_l = [0.0] * 7
        self._vel_prev_r = [0.0] * 7

        # ---- Velocity smoothing & limits (NEW) ----
        self.vel_limit = 2.0          # rad/s clamp
        self.slope_cap_k = 1.0       # clamp endpoint slopes to k*|secant| (tighter than 3.0)
        
        # Two-stage EMA LPF for extra smoothing at 1 kHz
        self.vel_lp_alpha1 = 0.05     # first pole (smaller => more smoothing)
        self.vel_lp_alpha2 = 0.20     # second pole
        self._vel_prev1_l = [0.0]*7
        self._vel_prev2_l = [0.0]*7
        self._vel_prev1_r = [0.0]*7
        self._vel_prev2_r = [0.0]*7
        
        self.dt = 0.04
        # Interpolation helpers (between stored MPC waypoints spaced by self.dt)
        self.samples_per_segment = max(1, int(round(self.dt / update_rate)))  # NEW
        self.seg_idx = 0        # NEW: current waypoint segment index (uses pair idx, idx+1)
        self.substep_idx = 0    # NEW: 1 ms substep inside the segment
        self.count = 0          # existing; keep updated alongside seg_idx

        self.ndof = 7
        self.joint_names_l = []
        self.joint_names_r = []
        self.assign_joint_names()
                # Mode selection
        self.interpolation_mode = False  # Set to False for simple 40ms reference updates
        self.interpolation_type = "cosine"  # Options: "linear", "quadratic", "cubic", "quintic"
        self.waypoint_index = 0  # For simple mode
                # Timer setup based on mode
                # Interpolation parameters
        self.vel_limit = 2.0
                # Smoothing parameters (for interpolation mode)
        self._vel_prev_simple_l = [0.0] * 7
        self._vel_prev_simple_r = [0.0] * 7
        if self.interpolation_mode:
            update_rate = 0.001  # 1ms for interpolation
            self.timer_for_publishing = self.create_timer(update_rate, self.publish_pose_interpolated)
        else:
            update_rate = 0.04   # 40ms for simple reference update
            self.timer_for_publishing = self.create_timer(update_rate, self.publish_pose_simple)

        #plotting requirements
        self.data_collection_start_time = None
        self.joint_timestamps = []  # Store actual timestamps for joint states
        self.storage_and_plot_service_ = self.create_service(Trigger,'/storage_and_plot_points',self.storage_and_plot)
        self.start_storing = False
        self.initial_state = True
        self.positions_l_list = []
        self.positions_r_list = []
        self.velocities_l_list = []
        self.velocities_r_list = []
        
        self.points_p_l_list = []
        self.points_p_r_list = []
        self.points_v_l_list = []
        self.points_v_r_list = []
        # Add these to your __init__ method:
        self.data_collection_start_time = None
        self.joint_timestamps = []  # Store actual timestamps for joint states
        self.reference_timestamps = []  # Store reference point timestamps
        self.system_delay = 0.001  # Estimated system delay in seconds (adjust based on your system)
        self.count = 0
        self.hold_pos = False

    def assign_joint_names(self):
        for i in range(self.ndof):
            self.joint_names_l.append(self.m_arm_id_l + "_joint" + str(i + 1))
            self.joint_names_r.append(self.m_arm_id_r + "_joint" + str(i + 1))
 
    def storage_and_plot(self, request, response):
        self.start_storing = False
        response.success = False
        if len(self.points_p_l_list) < 2 or len(self.positions_l_list) < 2:
            print("Not enough data to plot")
            return response
        
                # --- Franka Panda joint limits (rad / rad/s) ---
        # Position limits per joint (J1..J7)
        panda_pos_limits = np.array([
            [-2.8973,  2.8973],   # J1
            [-1.7628,  1.7628],   # J2
            [-2.8973,  2.8973],   # J3
            [-3.0718, -0.0698],   # J4
            [-2.8973,  2.8973],   # J5
            [-0.0175,  3.7525],   # J6
            [-2.8973,  2.8973],   # J7
        ])

        # Max velocity per joint (rad/s). Use symmetric ± limits.
        panda_vel_max = np.array([2.175, 2.175, 2.175, 2.175, 2.610, 2.610, 2.610])

        # Helper: draw horizontal lines for pos/vel limits on an axes
        def _draw_pos_limits(ax, j):
            ax.axhline(panda_pos_limits[j, 0], linestyle=":", linewidth=3, label="Pos min" if j == 0 else None)
            ax.axhline(panda_pos_limits[j, 1], linestyle=":", linewidth=3, label="Pos max" if j == 0 else None)

        def _draw_vel_limits(ax, j):
            vmax = panda_vel_max[j]
            ax.axhline(-vmax, linestyle=":", linewidth=3, label="Vel min" if j == 0 else None)
            ax.axhline( vmax, linestyle=":", linewidth=3, label="Vel max" if j == 0 else None)


        # Convert to numpy arrays
        points_positions_l_arr = np.array(self.points_p_l_list)
        points_positions_r_arr = np.array(self.points_p_r_list)
        points_velocities_l_arr = np.array(self.points_v_l_list)
        points_velocities_r_arr = np.array(self.points_v_r_list)
        
        positions_l_arr = np.array(self.positions_l_list)
        positions_r_arr = np.array(self.positions_r_list)
        velocities_l_arr = np.array(self.velocities_l_list)
        velocities_r_arr = np.array(self.velocities_r_list)
        
        # Create time arrays
        times_positions = np.array(self.joint_timestamps)  # Actual timestamps
        
        # Reference times - use recorded timestamps if available, otherwise use 40ms intervals
        if len(self.reference_timestamps) == len(points_positions_l_arr):
            times_points = np.array(self.reference_timestamps)
        else:
            # Fallback to calculated times with delay
            times_points = np.arange(len(points_positions_l_arr)) * 0.04 + self.system_delay
        
                # === Output folder (project_dir/plots/YYYYmmdd_HHMMSS) ===
        project_dir = os.path.dirname(os.path.abspath(__file__))
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(project_dir, "plots", stamp)
        os.makedirs(out_dir, exist_ok=True)


        # Create 4 separate plots: Left/Right × Position/Velocity
        fig = plt.figure(figsize=(20, 15))
        
        # 1) Left arm positions
        plt.subplot(2, 2, 1)
        n_joints = min(7, positions_l_arr.shape[1])
        colors = plt.cm.tab10(np.linspace(0, 1, n_joints))
        
        for j in range(7):
            fig_pos = plt.figure(figsize=(12, 6), num=f"Joint {j+1} — Positions (Ref vs Actual)")
            fig_pos.suptitle(f"Joint {j+1} — Positions")

            # Left arm (subplot 1)
            axL = fig_pos.add_subplot(1, 2, 1)
            axL.plot(times_positions, positions_l_arr[:, j], linewidth=2.5)
            axL.scatter(times_points,    points_positions_l_arr[:, j], s=20, marker='o', linewidths=1.8 ,color='orange')
            if len(times_points) > 0:
                axL.axvline(x=self.system_delay, linestyle=':', alpha=0.7)
            axL.set_title("Left arm")
            axL.set_xlabel("Time (s)")
            axL.set_ylabel("Position (rad)")
            axL.grid(True, alpha=0.3)
            #axL.legend(loc="best")

            # Right arm (subplot 2)
            axR = fig_pos.add_subplot(1, 2, 2)
            axR.plot(times_positions, positions_r_arr[:, j], linewidth=2.5)
            axR.scatter(times_points,    points_positions_r_arr[:, j], s=20, marker='o', linewidths=1.8,color='orange')
            if len(times_points) > 0:
                axR.axvline(x=self.system_delay, linestyle=':', alpha=0.7)
            axR.set_title("Right arm")
            axR.set_xlabel("Time (s)")
            axR.set_ylabel("Position (rad)")
            axR.grid(True, alpha=0.3)
            #axR.legend(loc="best")
            _draw_pos_limits(axL, j)
            _draw_pos_limits(axR, j)

            # Optional: pad y-limits so lines are visible
            ymin = min(panda_pos_limits[j, 0], np.nanmin([positions_l_arr[:, j], positions_r_arr[:, j]]))
            ymax = max(panda_pos_limits[j, 1], np.nanmax([positions_l_arr[:, j], positions_r_arr[:, j]]))
            margin = 0.05 * (ymax - ymin + 1e-9)
            axL.set_ylim(ymin - margin, ymax + margin)
            axR.set_ylim(ymin - margin, ymax + margin)
            fig_pos.tight_layout()
                        # Save static figure
            fig_pos.savefig(os.path.join(out_dir, f"joint{j+1}_positions.png"), dpi=200)
                        # Save animation for positions


        # One figure per joint for velocities (refs vs actuals)
        for j in range(7):
            fig_vel = plt.figure(figsize=(12, 6), num=f"Joint {j+1} — Velocities (Ref vs Actual)")
            fig_vel.suptitle(f"Joint {j+1} — Velocities")

            # Left arm (subplot 1)
            axL = fig_vel.add_subplot(1, 2, 1)
            axL.plot(times_positions, velocities_l_arr[:, j], linewidth=2.5, )
            axL.scatter(times_points,    points_velocities_l_arr[:, j], s=20, marker='o', linewidths=0.8,color='orange')
            if len(times_points) > 0:
                axL.axvline(x=self.system_delay, linestyle=':', alpha=0.7)
            axL.set_title("Left arm")
            axL.set_xlabel("Time (s)")
            axL.set_ylabel("Velocity (rad/s)")
            axL.grid(True, alpha=0.3)
            #axL.legend(loc="best")

            # Right arm (subplot 2)
            axR = fig_vel.add_subplot(1, 2, 2)
            axR.plot(times_positions, velocities_r_arr[:, j], linewidth=2.5)
            axR.scatter(times_points,    points_velocities_r_arr[:, j],  s=20, marker='o', linewidths=0.8,color='orange')
            if len(times_points) > 0:
                axR.axvline(x=self.system_delay, linestyle=':', alpha=0.7)
            axR.set_title("Right arm")
            axR.set_xlabel("Time (s)")
            axR.set_ylabel("Velocity (rad/s)")
            axR.grid(True, alpha=0.3)
            #axR.legend(loc="best")
            _draw_vel_limits(axL, j)
            _draw_vel_limits(axR, j)

            # Optional: pad y-limits so lines are visible
            vmax = panda_vel_max[j]
            ymin = min(-vmax, np.nanmin([velocities_l_arr[:, j], velocities_r_arr[:, j]]))
            ymax = max( vmax, np.nanmax([velocities_l_arr[:, j], velocities_r_arr[:, j]]))
            margin = 0.05 * (ymax - ymin + 1e-9)
            axL.set_ylim(ymin - margin, ymax + margin)
            axR.set_ylim(ymin - margin, ymax + margin)

            fig_vel.tight_layout()
                        # Save static figure
            fig_vel.savefig(os.path.join(out_dir, f"joint{j+1}_velocities.png"), dpi=200)
                        # Save animation for velocities


        # ===================== OBJECT POSE (FK) & EE DISTANCE =====================
        # Helpers to evaluate CasADi functions in batch
        def _obj_pose_batch(f_objpose, q_seq: np.ndarray) -> np.ndarray:
            # q_seq: (N,7) -> (N,7): [px,py,pz,qx,qy,qz,qw]
            if q_seq.size == 0:
                return np.zeros((0,7))
            out = []
            for q in q_seq:
                dmq = ca.DM(q).reshape((-1,1))
                res = f_objpose(dmq)
                v = np.array(res.full()).ravel() if hasattr(res, "full") else np.asarray(res).ravel()
                if v.size != 7:
                    raise RuntimeError(f"get_obj_pose returned {v.size}, expected 7.")
                out.append(v)
            return np.vstack(out)

        def _fk_pos_only(f_fk, q_seq: np.ndarray) -> np.ndarray:
            # f_fk: casadi.Function; q_seq: (N,7) -> (N,3)
            if q_seq.size == 0:
                return np.zeros((0,3))
            pts = []
            for q in q_seq:
                dmq = ca.DM(q).reshape((-1,1))
                R = f_fk(dmq)
                arr = np.array(R.full()) if hasattr(R, "full") else np.array(R)
                if arr.shape == (4,4):
                    t = arr[0:3,3]
                elif arr.size == 16:
                    T = arr.reshape(4,4); t = T[0:3,3]
                elif arr.size >= 3:
                    t = arr.reshape(-1)[:3]
                else:
                    raise RuntimeError(f"Unexpected FK output shape {arr.shape}")
                pts.append(np.asarray(t, float).reshape(3))
            return np.vstack(pts)

        # CasADi function handles (do NOT call without args)
        f_obj_left = self.franka_left.get_obj_pose
        f_fk_left  = self.franka_left.robot_forward_kinematics_function()
        f_fk_right = self.franka_right.robot_forward_kinematics_function()

        # Object pose (measured / reference) using LEFT arm joints
        obj_meas = _obj_pose_batch(f_obj_left, positions_l_arr)            # (N,7)
        obj_ref  = _obj_pose_batch(f_obj_left, points_positions_l_arr)     # (M,7)

        # EE distance from measured joint states
        ee_left_pos  = _fk_pos_only(f_fk_left,  positions_l_arr)           # (N,3)
        ee_right_pos = _fk_pos_only(f_fk_right, positions_r_arr)           # (N,3)
        ee_distance  = np.linalg.norm(ee_left_pos - ee_right_pos, axis=1)  # (N,)


        # -------------------- Plot: Object Pose (Position & Orientation) --------------------
        # -------- Static plots: Object position components --------
        pos_labels = ["x","y","z"]
        for k, lab in enumerate(pos_labels):
            figp = plt.figure(figsize=(10,5))
            ax = figp.add_subplot(1,1,1)
            ax.plot(times_positions, obj_meas[:, k], linewidth=2.0, label=f"{lab} (meas)")
            if len(times_points) and len(obj_ref) > 0:
                ax.plot(times_points,   obj_ref[:,  k], 'o--', markersize=3, linewidth=1.2, color='orange',
                        label=f"{lab} (ref)")
            ax.set_title(f"Object position — {lab}(t)")
            ax.set_xlabel("Time (s)"); ax.set_ylabel("Position (m)")
            ax.grid(True, alpha=0.3); ax.legend(loc="best")
            figp.tight_layout()
            figp.savefig(os.path.join(out_dir, f"object_position_{lab}.png"), dpi=200, bbox_inches="tight")

        # -------- Static plots: Object orientation components --------
        ori_labels = ["qx","qy","qz","qw"]
        for k, lab in enumerate(ori_labels):
            figo = plt.figure(figsize=(10,5))
            ax = figo.add_subplot(1,1,1)
            ax.plot(times_positions, obj_meas[:, 3+k], linewidth=2.0, label=f"{lab} (meas)")
            if len(times_points) and len(obj_ref) > 0:
                ax.plot(times_points,   obj_ref[:,  3+k], 'o--', markersize=3, linewidth=1.2, color='orange',
                        label=f"{lab} (ref)")
            ax.set_title(f"Object orientation — {lab}(t)")
            ax.set_xlabel("Time (s)"); ax.set_ylabel("Unitless")
            ax.grid(True, alpha=0.3); ax.legend(loc="best")
            figo.tight_layout()
            figo.savefig(os.path.join(out_dir, f"object_orientation_{lab}.png"), dpi=200, bbox_inches="tight")


        # -------------------- Plot: EE Distance (measured) --------------------
        fig_dist = plt.figure(figsize=(10, 5), num="End-effector Distance (Measured)")
        axD = fig_dist.add_subplot(1, 1, 1)
        axD.plot(times_positions, ee_distance, linewidth=2.5)
        axD.set_title("‖EE_left − EE_right‖ (Measured)")
        axD.set_xlabel("Time (s)")
        axD.set_ylabel("Distance (m)")
        axD.grid(True, alpha=0.3)
        fig_dist.tight_layout()
        fig_dist.savefig(os.path.join(out_dir, "ee_distance_measured.png"), dpi=200, bbox_inches="tight")

        #plt.show()
                # === Helper to build & save a two-subplot animation for one joint ===


        # Print statistics
        print(f"Data collection summary:")
        print(f"- Reference points: {len(points_positions_l_arr)} (every ~40ms)")
        print(f"- Joint state samples: {len(positions_l_arr)}")
        if len(times_positions) > 0:
            total_time = times_positions[-1]
            print(f"- Total recording time: {total_time:.2f}s")
            print(f"- Avg joint state rate: {len(positions_l_arr)/total_time:.1f} Hz")
            print(f"- System delay: {self.system_delay*1000:.0f}ms")
        
        # Clear data
                # === Save a pickle with data & metadata ===
        payload = {
            "created_at": stamp,
            "system_delay": float(self.system_delay),
            "ndof": int(self.ndof),
            "arm_ids": {"left": self.m_arm_id_l, "right": self.m_arm_id_r},
            "joint_names": {"left": list(self.joint_names_l), "right": list(self.joint_names_r)},

            # timing
            "times_positions": np.asarray(times_positions),
            "times_points": np.asarray(times_points),

            # actual (measured)
            "positions_left": np.asarray(positions_l_arr),
            "positions_right": np.asarray(positions_r_arr),
            "velocities_left": np.asarray(velocities_l_arr),
            "velocities_right": np.asarray(velocities_r_arr),

            # reference
            "ref_positions_left": np.asarray(points_positions_l_arr),
            "ref_positions_right": np.asarray(points_positions_r_arr),
            "ref_velocities_left": np.asarray(points_velocities_l_arr),
            "ref_velocities_right": np.asarray(points_velocities_r_arr),

            # limits
            "panda_pos_limits": np.asarray(panda_pos_limits),
            "panda_vel_max": np.asarray(panda_vel_max),
            
            # object pose & ee distance
            "object_pose_measured_left": np.asarray(obj_meas),   # (N,7): [px,py,pz,qx,qy,qz,qw]
            "object_pose_reference_left": np.asarray(obj_ref),   # (M,7)
            "ee_left_pos_measured": np.asarray(ee_left_pos),     # (N,3)
            "ee_right_pos_measured": np.asarray(ee_right_pos),   # (N,3)
            "ee_distance_measured": np.asarray(ee_distance),     # (N,)
        }

        pkl_path = os.path.join(out_dir, "recording.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"Saved plots and pickle to: {out_dir}")

        # =========================
        # Build animations from PKL
        # =========================
        try:
            with open(pkl_path, "rb") as f:
                pk = pickle.load(f)
        except Exception as e:
            print(f"[anim] Could not load pickle for animations: {e}")
            self._clear_stored_data()
            return response

        # Prefer MP4 if ffmpeg is available, else GIF
        if animation.writers.is_available("ffmpeg"):
            writer = FFMpegWriter(fps=25, bitrate=2000)
            anim_ext = "mp4"
        else:
            writer = PillowWriter(fps=15)
            anim_ext = "gif"

        # ---------- Extract fields ----------
        t_meas = np.asarray(pk.get("times_positions", []), dtype=float)
        t_ref  = np.asarray(pk.get("times_points",    []), dtype=float)

        obj_meas = np.asarray(pk.get("object_pose_measured_left",  []), dtype=float)  # (N,7)
        obj_ref  = np.asarray(pk.get("object_pose_reference_left", []), dtype=float)  # (M,7)
        ee_dist  = np.asarray(pk.get("ee_distance_measured",       []), dtype=float)  # (N,)

        N = len(t_meas); M = len(t_ref)
        if N == 0:
            print("[anim] No measured timeline in pickle; skip animations.")
        else:
            # ===== Helper: step index for ref timeline (ZOH) =====
            def _kref_at_time(tcur: float) -> int:
                if M == 0:
                    return -1
                return int(np.searchsorted(t_ref, tcur, side="right") - 1)

            # ===== 3D animation of object position (measured + reference points) =====
            try:
                if obj_meas.shape[0] == N:
                    Pm = obj_meas[:, :3]  # measured positions
                    # bounds
                    xyz_all = [Pm]
                    if obj_ref.shape[0] > 0:
                        xyz_all.append(obj_ref[:, :3])
                    XYZ = np.vstack(xyz_all)
                    mins = np.nanmin(XYZ, axis=0); maxs = np.nanmax(XYZ, axis=0)
                    rng = np.maximum(maxs - mins, 1e-6)
                    pad = 0.08 * rng

                    fig3d = plt.figure(figsize=(7,6))
                    ax3d = fig3d.add_subplot(1,1,1, projection="3d")
                    ax3d.set_title("Object position (3D) — Measured vs Reference")
                    ax3d.set_xlabel("x (m)"); ax3d.set_ylabel("y (m)"); ax3d.set_zlabel("z (m)")
                    ax3d.set_xlim(mins[0]-pad[0], maxs[0]+pad[0])
                    ax3d.set_ylim(mins[1]-pad[1], maxs[1]+pad[1])
                    ax3d.set_zlim(mins[2]-pad[2], maxs[2]+pad[2])
                    # static reference scatter (if any)
                    if obj_ref.shape[0] > 0:
                        ax3d.scatter(obj_ref[:,0], obj_ref[:,1], obj_ref[:,2],
                                     s=8, marker='o', alpha=0.6, color='orange', label="ref")
                    # animated measured path + head
                    line3d, = ax3d.plot([], [], [], linewidth=2.0, label="meas")
                    head3d = ax3d.plot([Pm[0,0]], [Pm[0,1]], [Pm[0,2]], marker='o')[0]
                    ax3d.legend(loc="best")

                    # interval
                    if N > 1:
                        interval_ms = max(1, int((t_meas[-1]-t_meas[0])/(N-1)*1000))
                    else:
                        interval_ms = 40

                    def init3d():
                        line3d.set_data([], []); line3d.set_3d_properties([])
                        head3d.set_data([Pm[0,0]], [Pm[0,1]]); head3d.set_3d_properties([Pm[0,2]])
                        return line3d, head3d

                    def update3d(k):
                        k = int(k)
                        if k < 1: k = 1
                        line3d.set_data(Pm[:k,0], Pm[:k,1]); line3d.set_3d_properties(Pm[:k,2])
                        head3d.set_data([Pm[k-1,0]], [Pm[k-1,1]]); head3d.set_3d_properties([Pm[k-1,2]])
                        return line3d, head3d

                    ani3d = FuncAnimation(fig3d, update3d, init_func=init3d,
                                          frames=N, interval=interval_ms, blit=False)
                    out3d = os.path.join(out_dir, f"object_position_3d_anim.{anim_ext}")
                    ani3d.save(out3d, writer=writer)
                    plt.close(fig3d)
                    print(f"[anim] Saved: {out3d}")
            except Exception as e:
                print(f"[anim] 3D position animation failed: {e}")

            # ===== Individual position component animations (x,y,z) =====
            try:
                if obj_meas.shape[0] == N:
                    labels = ["x","y","z"]
                    for i, lab in enumerate(labels):
                        figc = plt.figure(figsize=(9,4.5))
                        axc = figc.add_subplot(1,1,1)
                        (ln_meas,) = axc.plot([], [], linewidth=2.0, label=f"{lab} (meas)")
                        (ln_ref,)  = axc.plot([], [], 'o--', markersize=3, linewidth=1.2, color='orange',
                                              label=f"{lab} (ref)")
                        # y-lims from both streams
                        ys = [obj_meas[:,i]]
                        if obj_ref.shape[0] > 0: ys.append(obj_ref[:,i])
                        ymin = float(np.nanmin(np.concatenate(ys)))
                        ymax = float(np.nanmax(np.concatenate(ys)))
                        ypad = 0.05*(ymax-ymin+1e-9)
                        axc.set_xlim(0.0, float(t_meas[-1])); axc.set_ylim(ymin-ypad, ymax+ypad)
                        axc.set_title(f"Object position — {lab}(t) (Animated)")
                        axc.set_xlabel("Time (s)"); axc.set_ylabel("Position (m)")
                        axc.grid(True, alpha=0.3); axc.legend(loc="best")

                        def initc():
                            ln_meas.set_data([], []); ln_ref.set_data([], [])
                            return ln_meas, ln_ref

                        def updatec(k):
                            k = int(k); 
                            if k < 1: k = 1
                            tcur = t_meas[k-1]
                            ln_meas.set_data(t_meas[:k], obj_meas[:k,i])
                            # show ref up to current time (ZOH in time domain)
                            if M > 0:
                                kref = int(np.searchsorted(t_ref, tcur, side="right"))
                                ln_ref.set_data(t_ref[:kref], obj_ref[:kref,i])
                            return ln_meas, ln_ref

                        ani = FuncAnimation(figc, updatec, init_func=initc,
                                            frames=N, interval=interval_ms, blit=False)
                        outc = os.path.join(out_dir, f"object_position_{lab}_anim.{anim_ext}")
                        ani.save(outc, writer=writer); plt.close(figc)
                        print(f"[anim] Saved: {outc}")
            except Exception as e:
                print(f"[anim] Per-component position animations failed: {e}")

            # ===== Norms =====
            # 1) EE distance (measured) — you already had this; keeping it here.
            try:
                if ee_dist.shape[0] == N:
                    fig_d = plt.figure(figsize=(10, 5))
                    axD = fig_d.add_subplot(1, 1, 1)
                    (lineD,) = axD.plot([], [], linewidth=2.5)
                    axD.set_title("‖EE_left − EE_right‖ (Measured) — Animated")
                    axD.set_xlabel("Time (s)"); axD.set_ylabel("Distance (m)")
                    axD.grid(True, alpha=0.3)
                    dmin, dmax = float(np.nanmin(ee_dist)), float(np.nanmax(ee_dist))
                    dmargin = 0.05 * (dmax - dmin + 1e-9)
                    axD.set_xlim(0.0, float(t_meas[-1])); axD.set_ylim(dmin - dmargin, dmax + dmargin)

                    def init_dist():
                        lineD.set_data([], []); return (lineD,)

                    def update_dist(k):
                        k = int(k); 
                        if k < 1: k = 1
                        lineD.set_data(t_meas[:k], ee_dist[:k]); return (lineD,)

                    ani_dist = FuncAnimation(fig_d, update_dist, init_func=init_dist,
                                             frames=N, interval=interval_ms, blit=False)
                    out_dist = os.path.join(out_dir, f"ee_distance_measured_anim.{anim_ext}")
                    ani_dist.save(out_dist, writer=writer); plt.close(fig_d)
                    print(f"[anim] Saved: {out_dist}")
            except Exception as e:
                print(f"[anim] EE distance animation failed: {e}")

            # 2) Object position tracking error norm: ||p_meas(t) - p_ref_ZOH(t)|| 
            try:
                if obj_meas.shape[0] == N and obj_ref.shape[0] > 0:
                    # Build ZOH of ref position at measured times
                    pos_ref_held = np.full((N,3), np.nan, dtype=float)
                    for k in range(N):
                        kr = _kref_at_time(t_meas[k])
                        if kr >= 0:
                            pos_ref_held[k,:] = obj_ref[kr, :3]
                    # limit range to where ref exists
                    valid = ~np.any(np.isnan(pos_ref_held), axis=1)
                    if np.any(valid):
                        terr = np.linalg.norm(obj_meas[valid, :3] - pos_ref_held[valid,:], axis=1)
                        tvalid = t_meas[valid]
                        fig_e = plt.figure(figsize=(10,5))
                        axE = fig_e.add_subplot(1,1,1)
                        (lineE,) = axE.plot([], [], linewidth=2.2)
                        axE.set_title("‖p_obj(meas) − p_obj(ref)‖ — Animated")
                        axE.set_xlabel("Time (s)"); axE.set_ylabel("Position error (m)")
                        axE.grid(True, alpha=0.3)
                        emin, emax = float(np.nanmin(terr)), float(np.nanmax(terr))
                        emargin = 0.05*(emax-emin+1e-9)
                        axE.set_xlim(0.0, float(tvalid[-1])); axE.set_ylim(emin-emargin, emax+emargin)

                        def inite(): lineE.set_data([], []); return (lineE,)

                        def updatee(k):
                            k = int(k); 
                            if k < 1: k = 1
                            k = min(k, len(tvalid))
                            lineE.set_data(tvalid[:k], terr[:k]); return (lineE,)

                        # reuse interval_ms
                        ani_err = FuncAnimation(fig_e, updatee, init_func=inite,
                                                frames=len(tvalid), interval=interval_ms, blit=False)
                        out_err = os.path.join(out_dir, f"object_position_error_norm_anim.{anim_ext}")
                        ani_err.save(out_err, writer=writer); plt.close(fig_e)
                        print(f"[anim] Saved: {out_err}")
                    else:
                        print("[anim] No overlap between measured and reference times for error norm.")
            except Exception as e:
                print(f"[anim] Object position error norm animation failed: {e}")


        self._clear_stored_data()
        response.success = True
        return response
    
    def _clear_stored_data(self):
        """Helper method to clear all stored data"""
        self.positions_l_list.clear()
        self.positions_r_list.clear()
        self.velocities_l_list.clear()
        self.velocities_r_list.clear()
        self.points_p_l_list.clear()
        self.points_p_r_list.clear()
        self.points_v_l_list.clear()
        self.points_v_r_list.clear()
        self.joint_timestamps.clear()
        self.reference_timestamps.clear()
        self.data_collection_start_time = None
        self.initial_state = True
        if hasattr(self, 'pre_execution_buffer_time'):
            delattr(self, 'pre_execution_buffer_time')

    def joint_state_callback(self, msg):
        if msg and self.count < 10: #guard against noisy readings to robot
            # Parse joint states
            for i in range(2 * self.ndof):
                for q in range(self.ndof):
                    if msg.name[i] == self.joint_names_l[q]:
                        self.joint_position_l[q] = msg.position[i]
                        self.joint_velocity_l[q] = msg.velocity[i]
                    if msg.name[i] == self.joint_names_r[q]:
                        self.joint_position_r[q] = msg.position[i]
                        self.joint_velocity_r[q] = msg.velocity[i]

            # Store data with proper timing - record more frequently during execution
            current_time = self.get_clock().now().nanoseconds / 1e9
            #print(self.count)
            if self.start_storing or self.count < 205:
                if self.data_collection_start_time is None:
                    self.data_collection_start_time = current_time

                # Store relative time from start of collection
                relative_time = current_time - self.data_collection_start_time
                self.joint_timestamps.append(relative_time)

                # Store positions and velocities
                self.positions_l_list.append(self.joint_position_l.copy())
                self.positions_r_list.append(self.joint_position_r.copy())
                self.velocities_l_list.append(self.joint_velocity_l.copy())
                self.velocities_r_list.append(self.joint_velocity_r.copy())
            # Also record some data before start_storing becomes True (pre-execution buffer)
            elif hasattr(self, 'pre_execution_buffer_time') and \
                 (current_time - self.pre_execution_buffer_time) < 0.5:  # 500ms before
                if self.data_collection_start_time is None:
                    self.data_collection_start_time = current_time - 0.5

                relative_time = current_time - self.data_collection_start_time
                self.joint_timestamps.append(relative_time)
                self.positions_l_list.append(self.joint_position_l.copy())
                self.positions_r_list.append(self.joint_position_r.copy())
                self.velocities_l_list.append(self.joint_velocity_l.copy())
                self.velocities_r_list.append(self.joint_velocity_r.copy())
            if self.hold_pos:
                self.count+=1
            if self.count > 10:
                self.count = 10
    def listener_callback(self, msg: JointTrajectory):
        if msg.points:
            if not self.start_storing:
                # Start pre-execution buffer
                self.pre_execution_buffer_time = self.get_clock().now().nanoseconds / 1e9
                # Reset timing on first message
                self.data_collection_start_time = None
                self.joint_timestamps.clear()
                self.reference_timestamps.clear()
                # Clear previous data
                self._clear_stored_data()

            self.start_storing = True
            self.hold_pos = False
            # Record timestamp for this reference
            current_time = self.get_clock().now().nanoseconds / 1e9
            if self.data_collection_start_time is not None:
                ref_relative_time = current_time - self.data_collection_start_time
                self.reference_timestamps.append(ref_relative_time)

            # Extract points (assuming your structure)
            self.count = 0
            for i in range(2):
                if i < len(msg.points) and (i+2) < len(msg.points):
                    point_l = msg.points[i]
                    point_r = msg.points[i+2]
                    self.points_list_l.append(point_l)
                    self.points_list_r.append(point_r)
                    #print(point_l.positions[0])
                    # Store reference data
                    self.points_p_l_list.append(list(point_l.positions))
                    self.points_p_r_list.append(list(point_r.positions))
                    self.points_v_l_list.append(list(point_l.velocities))
                    self.points_v_r_list.append(list(point_r.velocities))

            self.available = True
        else:
            print("No message points received")

    def _quintic_posonly_softlim(self, p0, p1, s, T, v_ref0, v_ref1):
        """
        p0 , p1     : 7-D start / end positions           (lists or arrays)
        v_ref0, v_ref1 : 7-D *reference* endpoint velocities
                         (what you want the curve to stay near; can be zeros)
        s  : 0 … 1  : normalised time inside the segment
        T  : float  : segment duration (self.dt)

        returns  pos[], vel[]  (both length-7)  with vel softly limited.
        """
        # ---------- raw minimum-jerk basis ---------------------------------
        s2, s3, s4, s5 = s*s, s*s*s, s*s*s*s, s*s*s*s*s
        h  = 10*s3 - 15*s4 +  6*s5
        dh = (30*s2 - 60*s3 + 30*s4) / T

        p0 = np.asarray(p0, dtype=float)
        p1 = np.asarray(p1, dtype=float)

        pos = p0 + (p1 - p0) * h
        vel = (p1 - p0) * dh                        # (unclamped)

        # ---------- smooth clamp toward reference --------------------------
        #   vel_clamped = v_ref + Δv * tanh( Δv / v_soft )
        v_ref0 = np.asarray(v_ref0, dtype=float)
        v_ref1 = np.asarray(v_ref1, dtype=float)
        v_ref  = (1.0 - s) * v_ref0 + s * v_ref1    # linear blend of refs

        v_soft = 0.3          # (rad/s) width of transition to the clamp
        vel = v_ref + np.tanh((vel - v_ref) / v_soft) * v_soft

        # ---------- final absolute safety limit ----------------------------
        vel = np.clip(vel, -self.vel_limit, self.vel_limit)

        return pos.tolist(), vel.tolist()

    def publish_pose_simple(self):
        """
        Simple mode: Update reference every 40ms with zero-order hold
        """
        if not self.available or not self.points_list_l or not self.points_list_r:
            self.joint_position_l = np.array(
            [0, -0.7853981633974483, 0, -2.356194490192345, 0, 1.5707963267948966, 0.7853981633974483]
        )
            self.joint_position_r = np.array(
            [0, -0.7853981633974483, 0, -2.356194490192345, 0, 1.5707963267948966, 0.7853981633974483]
        )
            self._publish_hold_position()
            return

        # Check if we have more waypoints
        if self.waypoint_index >= len(self.points_list_l):
            self.available = False
            self._publish_hold_position()
            self.start_storing = False
            if self.count<205:
                self.hold_pos = True
            else:
                self.hold_pos = False
        
            return

        # Get current waypoints
        point_l = self.points_list_l[self.waypoint_index]
        point_r = self.points_list_r[self.waypoint_index]

        # Create output points
        out_l = JointTrajectoryPoint()
        out_l.positions = [float(x) for x in point_l.positions]
        out_l.velocities = [float(x) for x in point_l.velocities]

        out_r = JointTrajectoryPoint()
        out_r.positions = [float(x) for x in point_r.positions]
        out_r.velocities = [float(x) for x in point_r.velocities]

        # Publish
        self._publish_commands(out_l, out_r)

        # Advance to next waypoint
        self.waypoint_index += 1
        print(f"Published waypoint {self.waypoint_index-1}")

    def _quintic_interp(self, p0, v0, p1, v1, s, T):
        """
        Cubic Hermite with monotonic, slope-limited endpoint tangents + absolute vel clamp.
        p0, p1, v0, v1: lists of length 7 (positions & velocities at waypoints)
        s in [0,1], T = segment duration (self.dt). Returns (pos, vel).
        """
        # 1) Start with copies and clamp raw endpoint velocities to absolute limits
        v0_l = [float(np.clip(v, -self.vel_limit, self.vel_limit)) for v in v0]
        v1_l = [float(np.clip(v, -self.vel_limit, self.vel_limit)) for v in v1]

        # 2) Monotonicity: per-joint Fritsch–Carlson-style limiting against secant
        for i in range(7):
            delta = (p1[i] - p0[i]) / T  # secant slope over the segment
            if abs(delta) < 1e-12:
                # flat segment → zero endpoint slopes to avoid ringing
                v0_l[i] = 0.0
                v1_l[i] = 0.0
                continue
            # if endpoint slope fights the secant, zero it
            if v0_l[i] * delta < 0.0:
                v0_l[i] = 0.0
            if v1_l[i] * delta < 0.0:
                v1_l[i] = 0.0
            # clamp magnitudes to k*|secant| (tighter than classic 3×)
            limit = self.slope_cap_k * abs(delta)
            v0_l[i] = float(np.clip(v0_l[i], -limit, limit))
            v1_l[i] = float(np.clip(v1_l[i], -limit, limit))

        # 3) Standard cubic Hermite basis
        h00 =  2*s**3 - 3*s**2 + 1
        h10 =    s**3 - 2*s**2 + s
        h01 = -2*s**3 + 3*s**2
        h11 =    s**3 -   s**2

        dh00 =  6*s**2 - 6*s
        dh10 =  3*s**2 - 4*s + 1
        dh01 = -6*s**2 + 6*s
        dh11 =  3*s**2 - 2*s

        # 4) Interpolated position & velocity (vel = d/dt)
        pos = [h00*p0[i] + h10*T*v0_l[i] + h01*p1[i] + h11*T*v1_l[i] for i in range(7)]
        vel = [(dh00*p0[i] + dh10*T*v0_l[i] + dh01*p1[i] + dh11*T*v1_l[i]) / T for i in range(7)]

        # 5) Final absolute clamp on instantaneous velocity
        vel = [float(np.clip(v, -self.vel_limit, self.vel_limit)) for v in vel]
        return pos, vel

    def publish_pose_interpolated(self):
        """
        Interpolation mode: 1ms updates with interpolation between waypoints
        """
        if not self.available or not self.points_list_l or not self.points_list_r:
            self._publish_hold_position()
            return

        if len(self.points_list_l) < 2 or len(self.points_list_r) < 2:
            self._publish_hold_position()
            return

        total_points = min(len(self.points_list_l), len(self.points_list_r))
        
        # Calculate global time and find segment
        dt_ms = 0.001  # 1ms update rate
        current_time = self.count * dt_ms
        segment_duration = self.dt  # 0.04s per segment
        
        segment_idx = int(current_time / segment_duration)
        
        if segment_idx >= total_points - 1:
            self.available = False
            self._publish_hold_position()
            return
        
        # Interpolation parameter [0, 1]
        t_in_segment = current_time - (segment_idx * segment_duration)
        alpha = t_in_segment / segment_duration
        
        # Get waypoints for interpolation
        p0l = self.points_list_l[segment_idx]
        p1l = self.points_list_l[segment_idx + 1]
        p0r = self.points_list_r[segment_idx]
        p1r = self.points_list_r[segment_idx + 1]

        # Select interpolation method
        if self.interpolation_type == "linear":
            pos_l, vel_l = self._linear_interp(p0l.positions, p0l.velocities, p1l.positions, p1l.velocities, alpha, segment_duration)
            pos_r, vel_r = self._linear_interp(p0r.positions, p0r.velocities, p1r.positions, p1r.velocities, alpha, segment_duration)
        elif self.interpolation_type == "quadratic":
            pos_l, vel_l = self._quadratic_interp(p0l.positions, p0l.velocities, p1l.positions, p1l.velocities, alpha, segment_duration)
            pos_r, vel_r = self._quadratic_interp(p0r.positions, p0r.velocities, p1r.positions, p1r.velocities, alpha, segment_duration)
        elif self.interpolation_type == "cubic":
            pos_l, vel_l = self._cubic_interp(p0l.positions, p0l.velocities, p1l.positions, p1l.velocities, alpha, segment_duration)
            pos_r, vel_r = self._cubic_interp(p0r.positions, p0r.velocities, p1r.positions, p1r.velocities, alpha, segment_duration)
        elif self.interpolation_type == "quintic":
            pos_l, vel_l = self._quintic_posonly_softlim(
                p0l.positions, p1l.positions,
                alpha,               # ← was t_in_segment
                segment_duration,
                p0l.velocities, p1l.velocities)
        
            pos_r, vel_r = self._quintic_posonly_softlim(
                p0r.positions, p1r.positions,
                alpha,               # ← was t_in_segment
                segment_duration,
                p0r.velocities, p1r.velocities)
        elif self.interpolation_type == "cosine":
             pos_l, vel_l = self._sigmoid_interp(p0l.positions, None,
                                                p1l.positions, None,
                                                alpha, segment_duration,k=2.1)
             pos_r, vel_r = self._sigmoid_interp(p0r.positions, None,
                                                p1r.positions, None,
                                                alpha, segment_duration,k=2.1)

        else:
            raise ValueError(f"Unknown interpolation type: {self.interpolation_type}")

        ## Optional light smoothing
        #vel_l = self._minimal_smooth(vel_l, left=True)
        #vel_r = self._minimal_smooth(vel_r, left=False)
#
        ## Safety clamp
        #vel_l = [np.clip(v, -self.vel_limit, self.vel_limit) for v in vel_l]
        #vel_r = [np.clip(v, -self.vel_limit, self.vel_limit) for v in vel_r]

        # Create output points
        out_l = JointTrajectoryPoint()
        out_l.positions = [float(x) for x in pos_l]
        out_l.velocities = [float(x) for x in vel_l]

        out_r = JointTrajectoryPoint()
        out_r.positions = [float(x) for x in pos_r]
        out_r.velocities = [float(x) for x in vel_r]

        # Publish
        self._publish_commands(out_l, out_r)
        self.count += 1

    def _sigmoid_interp(self, p0, v0, p1, v1, s, T, k=8.0):
        """
        Logistic interpolation:      f(s) = (1 - e^{-k(s-0.5)}) / (1 + e^{-k(s-0.5)})
        Symmetric, C^∞, tunable steepness (k).

        k ≈ 6-10 gives a shape similar to quintic minimum-jerk.
        """
        # centre & scale so that f(0)=0, f(1)=1
        sig = lambda x: 1.0/(1.0 + np.exp(-x))
        h   = (sig(k*(s-0.5)) - sig(-0.5*k)) / (sig( 0.5*k) - sig(-0.5*k))

        pos = [p0[i] + (p1[i] - p0[i]) * h for i in range(7)]

        # derivative wrt s
        dh_ds = k * np.exp(-k*(s-0.5)) / (1 + np.exp(-k*(s-0.5)))**2
        # chain rule: ds/dt = 1/T
        vel = [(p1[i] - p0[i]) * dh_ds / T for i in range(7)]

        return pos, vel

    def _quintic_posonly_softlim(self, p0, p1, s, T, v_ref0, v_ref1):
        """
        Quintic minimum-jerk with a smooth tanh clamp around the *reference*
        velocities v_ref0/v_ref1 and a hard ±self.vel_limit safety cap.

        Parameters
        ----------
        p0, p1   : iterable(7)   – joint positions at segment endpoints
        s        : float 0…1     – *normalised* time inside this segment
        T        : float >0      – segment duration in [s]
        v_ref0/1 : iterable(7)   – desired velocities at the endpoints
        """
        # ------- quintic (minimum-jerk) basis ----------------------------------
        s2, s3, s4, s5 = s*s, s*s*s, s*s*s*s, s*s*s*s*s
        h  = 10*s3 - 15*s4 +  6*s5
        dh = (30*s2 - 60*s3 + 30*s4) / T  # d(h)/dt

        p0  = np.asarray(p0,   dtype=float)
        p1  = np.asarray(p1,   dtype=float)
        dv  = p1 - p0

        pos = p0 + dv * h
        vel_raw = dv * dh                   # unconstrained velocity

        # ------- blend of reference endpoint velocities -----------------------
        v_ref0 = np.asarray(v_ref0, dtype=float)
        v_ref1 = np.asarray(v_ref1, dtype=float)
        v_ref  = (1.0 - s) * v_ref0 + s * v_ref1

        # ------- smooth clamp (tanh) around the reference ---------------------
        v_soft = 0.30                       # width of transition [rad/s]
        vel_soft = v_ref + v_soft * np.tanh((vel_raw - v_ref) / v_soft)

        # ------- final hard safety cap ----------------------------------------
        vel_safe = np.clip(vel_soft, -self.vel_limit, self.vel_limit)

        return pos.tolist(), vel_safe.tolist()

    def _cosine_interp(self, p0, v0, p1, v1, s, T):
        """
        Cosine ease-in/out (no polynomials).

        p0, p1 : endpoint positions (len-7)
        s      : normalised time 0…1
        T      : segment duration [s]      (needed only for velocity)
        """
        # position
        h  = 0.5 * (1 - np.cos(np.pi * s))          # 0 → 1 with zero slope
        pos = [p0[i] + (p1[i] - p0[i]) * h for i in range(7)]

        # velocity  d/dt of the above
        dh = 0.5 * np.pi * np.sin(np.pi * s) / T
        vel = [(p1[i] - p0[i]) * dh for i in range(7)]

        return pos, vel

    def _publish_hold_position(self):
        """Publish current joint positions with zero velocity"""
        if self.points_list_l and self.points_list_r and not self.available:
            # Use last waypoint
            last_l = self.points_list_l[-1]
            last_r = self.points_list_r[-1]
            
            out_l = JointTrajectoryPoint()
            out_l.positions = [float(x) for x in last_l.positions]
            out_l.velocities = [0.0] * 7

            out_r = JointTrajectoryPoint()
            out_r.positions = [float(x) for x in last_r.positions]
            out_r.velocities = [0.0] * 7
        else:
            # Use current joint positions
            out_l = JointTrajectoryPoint()
            out_l.positions = [float(self.joint_position_l[i]) for i in range(7)]
            out_l.velocities = [0.0] * 7

            out_r = JointTrajectoryPoint()
            out_r.positions = [float(self.joint_position_r[i]) for i in range(7)]
            out_r.velocities = [0.0] * 7

        self._publish_commands(out_l, out_r)

    def _publish_commands(self, out_l, out_r):
        """Common publishing function"""
        self.left_command.values = out_l.positions
        self.left_command.values_dot = out_l.velocities
        self.right_command.values = out_r.positions
        self.right_command.values_dot = out_r.velocities

        self._left_points_publisher.publish(out_l)
        self._right_points_publisher.publish(out_r)
        self._left_command_publisher.publish(self.left_command)
        self._right_command_publisher.publish(self.right_command)

    # ===== INTERPOLATION METHODS =====

    def _linear_interp(self, p0, v0, p1, v1, alpha, T):
        """Simple linear interpolation for both position and velocity"""
        pos = [p0[i] + alpha * (p1[i] - p0[i]) for i in range(7)]
        vel = [v0[i] + alpha * (v1[i] - v0[i]) for i in range(7)]
        return pos, vel

    def _quadratic_interp(self, p0, v0, p1, v1, alpha, T):
        """Quadratic position interpolation with linear velocity"""
        pos = []
        vel = []
        
        for i in range(7):
            # Linear velocity interpolation
            v = v0[i] + alpha * (v1[i] - v0[i])
            vel.append(v)
            
            # Quadratic position: p(t) = p0 + v0*t + 0.5*a*t²
            t = alpha * T
            a = (v1[i] - v0[i]) / T
            p = p0[i] + v0[i] * t + 0.5 * a * t * t
            pos.append(p)
        
        return pos, vel

    def _cubic_interp(self, p0, v0, p1, v1, alpha, T):
        """Cubic Hermite interpolation"""
        s = alpha
        
        # Cubic Hermite basis functions
        h00 = 2*s**3 - 3*s**2 + 1
        h10 = s**3 - 2*s**2 + s
        h01 = -2*s**3 + 3*s**2
        h11 = s**3 - s**2

        dh00 = 6*s**2 - 6*s
        dh10 = 3*s**2 - 4*s + 1
        dh01 = -6*s**2 + 6*s
        dh11 = 3*s**2 - 2*s

        pos = [h00*p0[i] + h10*T*v0[i] + h01*p1[i] + h11*T*v1[i] for i in range(7)]
        vel = [(dh00*p0[i] + dh10*T*v0[i] + dh01*p1[i] + dh11*T*v1[i]) / T for i in range(7)]
        
        return pos, vel

    #def _quintic_interp(self, p0, v0, p1, v1, alpha, T):
    #    """Quintic interpolation with zero acceleration at endpoints"""
    #    s = alpha
    #    a0 = [0.0] * 7  # Zero acceleration at start
    #    a1 = [0.0] * 7  # Zero acceleration at end
    #    
    #    s2, s3, s4, s5 = s*s, s*s*s, s*s*s*s, s*s*s*s*s
    #    
    #    # Quintic basis functions
    #    h00 = 1 - 10*s3 + 15*s4 - 6*s5
    #    h10 = s - 6*s3 + 8*s4 - 3*s5
    #    h20 = 0.5*(s2 - 3*s3 + 3*s4 - s5)
    #    h01 = 10*s3 - 15*s4 + 6*s5
    #    h11 = -4*s3 + 7*s4 - 3*s5
    #    h21 = 0.5*(s3 - 2*s4 + s5)
    #    
    #    # Velocity basis functions
    #    dh00 = (-30*s2 + 60*s3 - 30*s4) / T
    #    dh10 = (1 - 18*s2 + 32*s3 - 15*s4) / T
    #    dh20 = (s - 9*s2 + 12*s3 - 5*s4) / T
    #    dh01 = (30*s2 - 60*s3 + 30*s4) / T
    #    dh11 = (-12*s2 + 28*s3 - 15*s4) / T
    #    dh21 = (3*s2 - 8*s3 + 5*s4) / T
    #    
    #    pos = []
    #    vel = []
    #    
    #    for i in range(7):
    #        p = (h00 * p0[i] + h10 * T * v0[i] + h20 * T * T * a0[i] + 
    #             h01 * p1[i] + h11 * T * v1[i] + h21 * T * T * a1[i])
    #        pos.append(p)
    #        
    #        v = (dh00 * p0[i] + dh10 * T * v0[i] + dh20 * T * T * a0[i] + 
    #             dh01 * p1[i] + dh11 * T * v1[i] + dh21 * T * T * a1[i])
    #        vel.append(v)
    #    
    #    return pos, vel

    def _minimal_smooth(self, vel_in, left=True):
        """Optional light velocity smoothing"""
        alpha = 0.9  # Very light smoothing
        if left:
            prev = self._vel_prev_simple_l
        else:
            prev = self._vel_prev_simple_r

        smoothed = [alpha * v + (1.0 - alpha) * p for v, p in zip(vel_in, prev)]

        if left:
            self._vel_prev_simple_l = smoothed
        else:
            self._vel_prev_simple_r = smoothed

        return smoothed



def main(args=None):
    rclpy.init(args=args)
    node = DataRecorderNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Shutdown requested, plotting data...')
        node.plot()
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
