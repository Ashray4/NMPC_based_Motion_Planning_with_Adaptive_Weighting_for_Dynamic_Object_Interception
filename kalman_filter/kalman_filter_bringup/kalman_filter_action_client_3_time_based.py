#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, math, numpy as np, rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import Point, PointStamped  # ← PointStamped
from std_msgs.msg import Bool
from std_srvs.srv import Trigger, SetBool
from dual_mpc_closed_loop_interfaces.action import MpcClosedLoop
import spatial_casadi as sc
import casadi as ca
from sensor_msgs.msg import JointState
import matplotlib.pyplot as plt
import datetime
import pickle

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from dual_arm_mpc_formulation.dual_arm_mpc_formulation.solvers.casadi_solver.util import (
    generate_robot_kinematics,
)


# ───────── constant‑acceleration KF (true‑Δt aware) ─────────
class ConstantAccelKF:
    def __init__(self, g=9.81, sigma_a=5.0, sigma_r=0.03):
        self.g, self.sa, self.sr = g, sigma_a, sigma_r
        self.initialised = False
        self.last_dt = 0.033

    def _mats(self, dt):
        F = np.array(
            [
                [1, 0, 0, dt, 0, 0],
                [0, 1, 0, 0, dt, 0],
                [0, 0, 1, 0, 0, dt],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ]
        )
        B = np.array(
            [
                [0.5 * dt**2, 0, 0],
                [0, 0.5 * dt**2, 0],
                [0, 0, 0.5 * dt**2],
                [dt, 0, 0],
                [0, dt, 0],
                [0, 0, dt],
            ]
        )
        qpos = (dt**4) / 4 * self.sa**2
        qvel = (dt**2) * self.sa**2
        Q = np.block(
            [[qpos * np.eye(3), np.zeros((3, 3))], [np.zeros((3, 3)), qvel * np.eye(3)]]
        )
        return F, B, Q

    def initialize(self, pts, ts):
        dt = ts[1] - ts[0]
        vel = (pts[1] - pts[0]) / dt
        self.mu = np.hstack([pts[1], vel])
        self.P = np.eye(6) * 0.01
        self.t_last = ts[1]
        self.last_dt = dt
        self.initialised = True

    def update(self, z, t):
        if not self.initialised:
            return
        dt = max(t - self.t_last, 1e-6)
        self.t_last = t
        self.last_dt = dt
        F, B, Q = self._mats(dt)
        g = np.array([0, 0, -self.g])
        mu_p = F @ self.mu + B @ g
        P_p = F @ self.P @ F.T + Q
        H = np.block([[np.eye(3), np.zeros((3, 3))]])
        R = (self.sr**2) * np.eye(3)
        y = z - H @ mu_p
        S = H @ P_p @ H.T + R
        K = P_p @ H.T @ np.linalg.inv(S)
        self.mu = mu_p + K @ y
        self.P = (np.eye(6) - K @ H) @ P_p

    @property
    def position(self):
        return self.mu[:3]

    def predict_full_trajectory(self, *, horizon=2.0, dt=0.033):
        # caller supplies dt=0.033 for fast projection
        steps = int(horizon / dt)
        F, B, Q = self._mats(dt)
        g = np.array([0, 0, -self.g])
        mu = self.mu.copy()
        P = self.P.copy()
        traj = []
        for _ in range(steps):
            mu = F @ mu + B @ g
            P = F @ P @ F.T + Q
            traj.append(mu[:3].copy())
        return np.asarray(traj)

    # impact angle at Z=0 (unchanged)
    def predict_impact_angle(self):
        x, y, z = self.mu[:3]
        vx, vy, vz = self.mu[3:6]
        g = self.g
        a = -0.5 * g
        b = vz
        c = z
        disc = b * b - 4 * a * c
        if disc <= 0:
            return math.degrees(math.atan2(vz, math.hypot(vx, vy)))
        t_imp = (
            (-b + math.sqrt(disc)) / (2 * a)
            if (-b + math.sqrt(disc)) > 0
            else (-b - math.sqrt(disc)) / (2 * a)
        )
        v_imp_z = vz - g * t_imp
        return math.degrees(math.atan2(v_imp_z, math.hypot(vx, vy)))
    def current_angle(self):
        """Return the elevation angle of the current velocity vector."""
        vx, vy, vz = self.mu[3:6]
        return math.degrees(math.atan2(vz, math.hypot(vx, vy)))
    

# ───────── Node ─────────
class BallPredictorNode(Node):
    def __init__(self):
        super().__init__("ball_predictor_client_node")
        # parameters (unchanged defaults except horizon=2)
        self.declare_parameter("x_lim", [-0.5, 0.5])
        self.declare_parameter("y_lim", [-0.15, 0.15])
        self.declare_parameter("z_lim", [0.35, 0.75])
        self.declare_parameter("min_planning_time", 0.3)
        self.declare_parameter("update_threshold", 0.05)
        self.declare_parameter("prediction_horizon", 0.7)
        self.declare_parameter("position_noise_threshold", 0.02)
        self.declare_parameter("smoothing_window", 4)
        self.declare_parameter("max_position_change", 0.1)
        self.declare_parameter("sign_change_threshold", 0.1)
        self.declare_parameter("m_arm_id_l", "left")
        self.declare_parameter("m_arm_id_r", "right")
        self.declare_parameter("point_mode_selection", 0)
        # extract params
        self.x_lim = self.get_parameter("x_lim").value
        self.y_lim = self.get_parameter("y_lim").value
        self.z_lim = self.get_parameter("z_lim").value
        self.min_planning_time = self.get_parameter("min_planning_time").value
        self.update_threshold = self.get_parameter("update_threshold").value
        self.prediction_horizon = self.get_parameter("prediction_horizon").value
        self.smoothing_window = self.get_parameter("smoothing_window").value
        self.max_position_change = self.get_parameter("max_position_change").value
        self.sign_change_threshold = self.get_parameter("sign_change_threshold").value
        self.m_arm_id_l = (
            self.get_parameter("m_arm_id_l").get_parameter_value().string_value
        )
        self.m_arm_id_r = (
            self.get_parameter("m_arm_id_r").get_parameter_value().string_value
        )
        self.point_selection_mode = self.get_parameter(
            "point_mode_selection"
        ).value  # 0 -> min velocity 1 -> min norm

        # KF & buffers
        self.kf = ConstantAccelKF()
        self.kf_initialized = False
        self.measurement_history = []
        self.raw_targets = []
        self.sent_points_history = []
        self.frames_without_new = 0
        self.last_sent_point = None
        self.trajectory_start_time = None
        self.initiliaze_kf = True
        self.mpc_mode = True # True - end_cost False -adaptive end_cost
        self.ndof = 7

        # points selection algorithm
        self.candidate_sent = []
        self.max_norm_1 = 10
        self.r_end = 0.25
        self.r_adaptive = 0.3
        self.t_min = 0.02  # time required by robot to start moving

        self.ts = []           # list[float]  measurement/estimate timestamps (relative)
        self.meas_xyz = []     # list[np.array shape (3,)]
        self.est_xyz = []      # list[np.array shape (3,)]

        # store every prediction we made (with timestamps)
        self.pred_histories = []  # list of dicts: {"t0": float, "dt": float, "times": np.ndarray (M,), "traj": np.ndarray (M,3)}

        # store all targets sent to MPC + their send times
        self.sent_points_history = []       # list of [x,y,z]
        self.sent_points_history_time = []  # list of float (relative time)


        # pubs / subs / action
        self.prediction_pub = self.create_publisher(Point, "ball_prediction", 10)
        self.mpc_target_pub = self.create_publisher(Point, "mpc_target", 10)
        self.mpc_sent_pub = self.create_publisher(Bool, "mpc_sent", 10)
        self.create_service(SetBool, "plot_kf", self.plot_kf_callback)
        self.publish_zero_values()

        # ------ subscribe to PointStamped ------
        self.create_subscription(
            PointStamped, "/ball_position_universal", self.ball_position_callback, 10
        )
        self.subscription = self.create_subscription(
            JointState, "/joint_states", self.listener_callback, 10
        )
        self.joint_sub = False
        self.current_obj_pose = ca.DM([0.0, 0.0, 0.6, 0.0, 0.0, 0.0, 1.0])
        frankal_base_position = [0.0, -0.58, 0.0, 0, 0, 1.57]
        tip = "fr3_hand"
        self.franka_left = generate_robot_kinematics.RobotProperties(
            frankal_base_position, "franka_left", tip, True
        )
        self.joint_state_l = ca.DM.zeros(1, 7)
        self.joint_state_r = ca.DM.zeros(1, 7)
        self.joint_names_l = []
        self.joint_names_r = []
        self.assign_joint_names()
        self.create_service(Trigger, "home_pos", self.home_pos_callback)
        self.create_service(SetBool, "initiliaze_kf", self.initiliaze_kf_callback)
        self._action_client = ActionClient(
            self, MpcClosedLoop, "/dual_mpc/dual_mpc_planner"
        )
        self.moving_average = np.empty(3)
        self.tn1 = 0.0

    def plot_kf_callback(self, req, resp):
        """
        SetBool service:
          - data=True  -> save PNG + pickles using current buffers, then clear buffers
          - data=False -> do NOT save, just clear buffers
        Buffers cleared in both cases.
        """
        try:
            # Gather whether we should save
            do_save = bool(req.data)

            # Snapshot current buffers (so even if we clear, we still have local copies for saving)
            have_data = bool(self.ts)
            t_hist = np.array(self.ts, dtype=float) if have_data else np.array([])
            meas   = np.vstack(self.meas_xyz).astype(float) if have_data else np.empty((0,3))
            est    = np.vstack(self.est_xyz).astype(float)  if have_data else np.empty((0,3))

            # Latest prediction (or generate one if we decide to save & none logged)
            if do_save and have_data:
                if hasattr(self, "pred_histories") and self.pred_histories:
                    latest = self.pred_histories[-1]
                    t_pred = latest["times"]
                    traj_pred = latest["traj"]
                else:
                    # fallback: generate from current KF state
                    dt_pred = 0.005
                    traj_pred = self.kf.predict_full_trajectory(
                        horizon=self.prediction_horizon, dt=dt_pred
                    ).astype(float)
                    t0 = t_hist[-1] if t_hist.size else 0.0
                    t_pred = t0 + np.arange(traj_pred.shape[0], dtype=float) * dt_pred

            # Build outputs only if asked to save and we have data
            saved_paths = []
            if do_save and have_data:
                # ---------- figure (static) ----------
                fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
                labels = ["x (m)", "y (m)", "z (m)"]
                for i, ax in enumerate(axes):
                    ax.plot(t_hist, meas[:, i], linewidth=1, alpha=0.4, label="measured line")
                    ax.plot(t_hist, est[:,  i], linewidth=1, alpha=0.4, label="KF line")
                    ax.scatter(t_hist, meas[:, i], s=12, alpha=0.85, label="measured")
                    ax.scatter(t_hist, est[:,  i], s=12, marker="x", alpha=0.85, label="KF estimate")
                    if 'traj_pred' in locals() and traj_pred.size:
                        ax.plot(t_pred, traj_pred[:, i], linewidth=1.2, alpha=0.9, label="KF predicted")
                    ax.set_ylabel(labels[i])
                    ax.grid(True, linestyle="--", alpha=0.4)
                axes[-1].set_xlabel("time (s)")
                axes[0].legend(loc="upper right")
                fig.tight_layout()

                # ---------- save files ----------
                base_dir = os.path.dirname(os.path.abspath(__file__))
                plot_dir = os.path.join(base_dir, "plots")
                pkl_dir  = os.path.join(base_dir, "pickles")
                os.makedirs(plot_dir, exist_ok=True)
                os.makedirs(pkl_dir,  exist_ok=True)

                ts_str   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                png_path = os.path.join(plot_dir, f"kf_meas_est_pred_{ts_str}.png")
                fig.savefig(png_path, dpi=150)
                plt.close(fig)
                saved_paths.append(png_path)

                # assemble predictions/targets
                pred_all = []
                if hasattr(self, "pred_histories"):
                    for item in self.pred_histories:
                        pred_all.append({
                            "t0": float(item["t0"]),
                            "dt": float(item["dt"]),
                            "times": np.asarray(item["times"], dtype=float),
                            "traj":  np.asarray(item["traj"],  dtype=float),
                        })

                targets_times = np.asarray(getattr(self, "sent_points_history_time", []), dtype=float)
                targets       = np.asarray(getattr(self, "sent_points_history", []), dtype=float)

                # 3D pickle
                data_3d = {
                    "t_hist": t_hist,
                    "measured": meas,
                    "estimated": est,
                    "predicted_latest_times": t_pred if 't_pred' in locals() else np.array([]),
                    "predicted_latest_traj":  traj_pred if 'traj_pred' in locals() else np.empty((0,3)),
                    "predicted_all": pred_all,  # list of dicts
                    "targets_times": targets_times,
                    "targets": targets,
                }
                pkl3d_path = os.path.join(pkl_dir, f"kf_3d_full_{ts_str}.pkl")
                with open(pkl3d_path, "wb") as f:
                    pickle.dump(data_3d, f)
                saved_paths.append(pkl3d_path)

                # per-axis pickle
                axes_names = ["x", "y", "z"]
                per_axis = {}
                for i, name in enumerate(axes_names):
                    per_axis[name] = {
                        "t_hist": t_hist,
                        "measured": meas[:, i].copy() if have_data else np.array([]),
                        "estimated": est[:, i].copy() if have_data else np.array([]),
                        "predicted_latest_times": t_pred if 't_pred' in locals() else np.array([]),
                        "predicted_latest": traj_pred[:, i].copy() if ('traj_pred' in locals() and traj_pred.size) else np.array([]),
                        "predicted_all": [
                            {"times": np.asarray(item["times"], dtype=float),
                             "predicted": np.asarray(item["traj"][:, i], dtype=float)}
                            for item in self.pred_histories
                        ] if hasattr(self, "pred_histories") else [],
                        "targets_times": targets_times,
                        "targets": targets[:, i] if targets.size else np.array([]),
                    }
                pkl_axes_path = os.path.join(pkl_dir, f"kf_axes_full_{ts_str}.pkl")
                with open(pkl_axes_path, "wb") as f:
                    pickle.dump(per_axis, f)
                saved_paths.append(pkl_axes_path)

            # ---------- ALWAYS CLEAR BUFFERS ----------
            # time series / estimates
            self.ts.clear()
            self.meas_xyz.clear()
            self.est_xyz.clear()
            # predictions over time
            if hasattr(self, "pred_histories"):
                self.pred_histories.clear()
            # targets
            if hasattr(self, "sent_points_history"):
                self.sent_points_history.clear()
            if hasattr(self, "sent_points_history_time"):
                self.sent_points_history_time.clear()

            # ---------- response ----------
            resp.success = True
            if do_save and have_data:
                resp.message = "Saved files:\n" + "\n".join(saved_paths)
            elif do_save and not have_data:
                resp.message = "No data available to save (buffers were empty). Buffers cleared."
                resp.success = False
            else:
                resp.message = "Skipping save per request. Buffers cleared."
                resp.success = False
            return resp

        except Exception as e:
            # Even on failure, try to clear to honor the requirement
            try:
                self.ts.clear(); self.meas_xyz.clear(); self.est_xyz.clear()
                if hasattr(self, "pred_histories"): self.pred_histories.clear()
                if hasattr(self, "sent_points_history"): self.sent_points_history.clear()
                if hasattr(self, "sent_points_history_time"): self.sent_points_history_time.clear()
            except Exception:
                pass
            resp.success = False
            resp.message = f"plot_kf failed (buffers cleared): {e}"
            return resp


    def assign_joint_names(self):
        for i in range(self.ndof):
            self.joint_names_l.append(self.m_arm_id_l + "_joint" + str(i + 1))
            self.joint_names_r.append(self.m_arm_id_r + "_joint" + str(i + 1))

    # ---------- helpers ----------
    def publish_zero_values(self):
        z = Point()
        z.x = z.y = z.z = 0.0
        self.prediction_pub.publish(z)
        self.mpc_target_pub.publish(z)
        self.mpc_sent_pub.publish(Bool(data=False))

    def is_inside_clipped_sphere(
        self, point, center, radius=0.3, y_min=-0.15, y_max=0.15
    ):
        point = np.array(point, dtype=float)
        center = np.array(center, dtype=float)
        return (np.linalg.norm(point - center) <= radius) and (
            y_min <= point[1] <= y_max
        )

    # checks if in safe zone and also in safe sphere
    def is_in_safe_space(self, point, radius=0.3, y_min=-0.15, y_max=0.15):

        # given point and norms of the inner sphere and safe box
        point = np.array(point, dtype=float)
        success_norm_inner = False
        success_norm_obj = False
        inner_sphere_norm = None
        obj_circle_radius = 0.12
        obj_circle_norm = None

        # first check if in safe box
        success_safe_box = (
            self.x_lim[0] <= point[0] <= self.x_lim[1]
            and self.y_lim[0] <= point[1] <= self.y_lim[1]
            and self.z_lim[0] <= point[2] <= self.z_lim[1]
        )

        # if inside safe box zone get the norm from the sphere center and check if inside
        if success_safe_box:

            current_obj_position = np.asarray(
                self.current_obj_pose[0:3].full()
            ).flatten()
            # choose which sphere to test as per mpc mode
            clip_center = current_obj_position
            clip_radius = self.r_end if self.mpc_mode else self.r_adaptive
            inner_sphere_norm = np.linalg.norm(point - clip_center)

            success_norm_inner = (inner_sphere_norm <= clip_radius) and (
                self.y_lim[0] <= point[1] <= self.y_lim[1]
            )
            obj_circle_norm = np.linalg.norm(point - clip_center)

            success_norm_obj = (obj_circle_norm <= obj_circle_radius) and (
                self.y_lim[0] <= point[1] <= self.y_lim[1]
            )
        return (
            inner_sphere_norm,
            success_norm_inner,
            success_safe_box,
            success_norm_obj,
            obj_circle_norm,
        )

    def listener_callback(self, msg):
        if self.joint_names_l and self.joint_names_r and msg:
            self.joint_sub = True
            for i in range(2 * self.ndof):
                for q in range(self.ndof):
                    if msg.name[i] == self.joint_names_l[q]:
                        self.joint_state_l[q] = msg.position[i]
                    if msg.name[i] == self.joint_names_r[q]:
                        self.joint_state_r[q] = msg.position[i]
            self.current_obj_pose = self.franka_left.get_obj_pose(self.joint_state_l)

            if self.candidate_sent:
                if ca.norm_2(self.current_obj_pose[0:3] - self.candidate_sent) < 1e-3:
                    self.kf_initialized = False

    def initiliaze_kf_callback(self, request, response):

        self.initiliaze_kf = True
        self.mpc_mode = request.data
        response.success = True
        self.count = 0
        return response

    # ---------- main callback ----------
    def ball_position_callback(self, msg: PointStamped):
        if msg and self.initiliaze_kf:
            # true wall‑clock from header
            cand_inner_sphere = []
            cand_obj_sphere = []
            t_abs = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if self.trajectory_start_time is None:
                self.trajectory_start_time = t_abs
            t = t_abs - self.trajectory_start_time

            t_step = t - self.tn1
            self.tn1 = t
            best = None
            # print(t_step)
            meas = np.array([msg.point.x, msg.point.y, msg.point.z])
            self.measurement_history.append((t, meas))

            # initialise KF
            if not self.kf_initialized and len(self.measurement_history) >= 2:
                pts = np.array([p for _, p in self.measurement_history[-2:]])
                ts = np.array([ti for ti, _ in self.measurement_history[-2:]])
                self.kf.initialize(pts, ts)
                self.kf_initialized = True
            if not self.kf_initialized:
                return

            self.kf.update(meas, t)

            self.ts.append(float(t))
            self.meas_xyz.append(meas.copy())
            self.est_xyz.append(self.kf.position.copy())


            # predict the future trajectory from the current measuered and estimated point of kf
            dt_pred = 0.005
            traj = self.kf.predict_full_trajectory(
                horizon=self.prediction_horizon, dt=dt_pred
            )
            # time parameterize the given trajectory(time is relative to current time)
            times_future = np.arange(0.0, len(traj) * dt_pred, dt_pred)


            self.pred_histories.append({
                "t0": float(t),
                "dt": float(dt_pred),
                "times": (t + times_future).astype(float),  # absolute times
                "traj": traj.copy().astype(float)           # shape (M,3)
            })


            # find the points which are in the safe inner sphere with time_stamps
            count = 0
            norm_v = []
            norm_v_obj = []
            for p in traj:
                (
                    safe_inner_sphere_norm,
                    success_inner_norm,
                    success_safe_box_norm,
                    success_norm_obj_circle,
                    obj_circle_norm_circle,
                ) = self.is_in_safe_space(p)
                if success_safe_box_norm:
                    if success_norm_obj_circle:
                        cand_obj_sphere.append(
                            (
                                np.asarray(p, dtype=float).reshape(
                                    3,
                                ),
                                times_future[count],
                                obj_circle_norm_circle,
                            )
                        )
                        norm_v_obj.append(obj_circle_norm_circle)
                        print("cand_norm_obj:", p)
                    if (
                        success_inner_norm
                    ):  # if inner sphere time parameterize the points and store (time is relative to current time)
                        cand_inner_sphere.append(
                            (
                                np.asarray(p, dtype=float).reshape(
                                    3,
                                ),
                                times_future[count],
                                safe_inner_sphere_norm,
                            )
                        )
                        norm_v.append(safe_inner_sphere_norm)
                        print("cand_norm:", p)

                count += 1

            if cand_obj_sphere:
                print("found point/points near the current obj pose ", cand_obj_sphere)
                cand_intercept_times = []
                v_obj_req = []
                for i in range(len(cand_obj_sphere)):
                    cand_intercept_times.append(
                        abs(cand_obj_sphere[i][1] - self.t_min)
                    )
                    v_obj_req.append(
                        cand_obj_sphere[i][2]
                        / abs(cand_obj_sphere[i][1] - self.t_min)
                    )

                cand_min_velocity = cand_obj_sphere[v_obj_req.index(min(v_obj_req))][
                    0
                ].tolist()
                cand_min_norm = cand_obj_sphere[norm_v_obj.index(min(norm_v_obj))][0].tolist()

                match self.point_selection_mode:
                    case 0:
                        self.candidate_sent = cand_min_velocity
                    case 1:
                        self.candidate_sent = cand_min_norm
                    case _:
                        print("no point mode selected")
            
            elif cand_inner_sphere:
                # get the first intersection time relative and also in global time
                t_intersection_relative = cand_inner_sphere[-1][1]
                t_intersection_global = t + t_intersection_relative

                # the last intersection time relative and also in global time
                t_intersection_relative_final = cand_inner_sphere[0][1]
                t_intersection_global_final = t + t_intersection_relative_final

                # find the intercept points for the robot from current object pose and obj velocities to reach there
                cand_intercept_times = []
                v_obj_req = []
                for i in range(len(cand_inner_sphere)):
                    cand_intercept_times.append(
                        abs(cand_inner_sphere[i][1] - self.t_min)
                    )
                    v_obj_req.append(
                        cand_inner_sphere[i][2]
                        / abs(cand_inner_sphere[i][1] - self.t_min)
                    )

                cand_min_velocity = cand_inner_sphere[v_obj_req.index(min(v_obj_req))][
                    0
                ].tolist()
                cand_min_norm = cand_inner_sphere[norm_v.index(min(norm_v))][0].tolist()

                match self.point_selection_mode:
                    case 0:
                        self.candidate_sent = cand_min_velocity
                    case 1:
                        self.candidate_sent = cand_min_norm
                    case _:
                        print("no point mode selected")

                self.frames_without_new = 0
                # add a check for velocity limits later

            else:
                print("STALE TARGET RESETING")
                self.candidate_sent.clear()
                
            if self.candidate_sent:
                self.send_to_mpc(self.candidate_sent, t, t + self.min_planning_time)

    # ---------- send to MPC ----------
    def send_to_mpc(self, target_point, current_time, predicted_time):
        self.mpc_target_pub.publish(
            Point(
                x=float(target_point[0]),
                y=float(target_point[1]),
                z=float(target_point[2]),
            )
        )
        self.mpc_sent_pub.publish(Bool(data=True))
        self.candidate_sent = target_point
        elev = self.kf.predict_impact_angle()
        elev = 45 #min(abs(elev), 35.0)
        quat_dm = sc.Rotation.from_euler("xyz", [0, elev, 0], degrees=True).as_quat()
        quat = [float(quat_dm[i]) for i in range(int(quat_dm.size1()))]

        goal = MpcClosedLoop.Goal()
        goal.target_object_pose = [
            float(target_point[0]),
            float(target_point[1]),
            float(target_point[2]),
            *quat,
        ]
        goal.final_error = 1e-6
        if self.mpc_mode:
            goal.skill_mode = 0
        else:
            goal.skill_mode = 2
        self._action_client.send_goal_async(goal)

        self.sent_points_history.append([float(target_point[0]), float(target_point[1]), float(target_point[2])])
        self.sent_points_history_time.append(float(current_time))

        self.get_logger().info(f"SENT MPC avg {target_point} elev={elev:.1f}°")
        self.last_sent_point = target_point.copy()

    # ---------- home‑pose service ----------
    def home_pos_callback(self, req, resp):
        quat = sc.Rotation.from_euler("xyz", [0, 0, 0], degrees=True).as_quat()
        q = [float(quat[i]) for i in range(int(quat.size1()))]
        goal = MpcClosedLoop.Goal()
        goal.target_object_pose = [0.0, 0.0, 0.590282, *q]
        goal.final_error = 1e-6
        goal.skill_mode = 3
        self._action_client.send_goal_async(goal)
        resp.success = True
        resp.message = "Home pose sent"
        return resp


# ───────── main ─────────
def main(args=None):
    rclpy.init(args=args)
    node = BallPredictorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
