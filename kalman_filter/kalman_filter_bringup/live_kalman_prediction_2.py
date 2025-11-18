#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Live Kalman‑filter trajectory collector
Coordinate convention
  X  Forward / Back (robot base)
  Y  Left    / Right
  Z  Up      / Down
"""

import os, sys, datetime, pickle, inspect
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped

# ─────────────────────────────────────────────────────────────
#  Constant‑acceleration Kalman filter — true‑Δt aware
# ─────────────────────────────────────────────────────────────
class ConstantAccelKF:
    def __init__(self, g=9.81, sigma_a=5.0, sigma_r=0.03):
        self.g, self.sa, self.sr = g, sigma_a, sigma_r
        self.initialised = False
        self.last_dt = 0.033                        # default

    def _mats(self, dt):
        """State‑transition, control, and process‑noise matrices for dt."""
        F = np.array([[1,0,0,dt,0,0],
                      [0,1,0,0,dt,0],
                      [0,0,1,0,0,dt],
                      [0,0,0,1,0,0 ],
                      [0,0,0,0,1,0 ],
                      [0,0,0,0,0,1 ]], float)
        B = np.array([[0.5*dt**2,0,0],
                      [0,0.5*dt**2,0],
                      [0,0,0.5*dt**2],
                      [dt,0,0],
                      [0,dt,0],
                      [0,0,dt]], float)
        q_pos = (dt**4)/4 * self.sa**2
        q_vel = (dt**2)    * self.sa**2
        Q = np.block([[q_pos*np.eye(3), np.zeros((3,3))],
                      [np.zeros((3,3)), q_vel*np.eye(3)]])
        return F, B, Q

    # ---------- public API ----------
    def initialize(self, pts, ts):
        dt  = ts[1] - ts[0]
        vel = (pts[1] - pts[0]) / dt
        self.mu = np.hstack([pts[1], vel])
        self.P  = np.eye(6) * 0.01
        self.t_last = ts[1]
        self.last_dt = dt
        self.initialised = True

    def update(self, z, t):
        if not self.initialised:
            return
        dt = max(t - self.t_last, 1e-6)            # guard against 0 / negative
        self.t_last  = t
        self.last_dt = dt
        F, B, Q = self._mats(dt)
        g_vec   = np.array([0,0,-self.g])

        # predict
        mu_p = F @ self.mu + B @ g_vec
        P_p  = F @ self.P @ F.T + Q

        # correct
        H = np.block([[np.eye(3), np.zeros((3,3))]])
        R = (self.sr**2) * np.eye(3)
        y  = z - H @ mu_p
        S  = H @ P_p @ H.T + R
        K  = P_p @ H.T @ np.linalg.inv(S)
        self.mu = mu_p + K @ y
        self.P  = (np.eye(6) - K @ H) @ P_p

    def get_state(self):
        return self.mu.copy()

    def predict_full_trajectory(self, *, horizon=2.0, dt=None):
        """Forward integrate for 'horizon' seconds with step dt (defaults to last_dt)."""
        dt = self.last_dt if dt is None else dt
        steps = max(int(horizon / dt), 1)
        F, B, Q = self._mats(dt)
        g_vec = np.array([0,0,-self.g])

        mu = self.mu.copy()
        P  = self.P.copy()
        traj = []
        for _ in range(steps):
            mu = F @ mu + B @ g_vec
            P  = F @ P  @ F.T + Q
            traj.append(mu[:3].copy())
        return np.asarray(traj)

# ─────────────────────────────────────────────────────────────
#  ROS 2 node
# ─────────────────────────────────────────────────────────────
class KalmanFilterDataCollector(Node):
    def __init__(self):
        super().__init__("kalman_data_collector")

        # ─── buffers
        self.measurement_history = []
        self.estimate_history    = []
        self.predicted_trajectories = []
        self.sent_targets        = []
        self.sent_targets_frames = []
        self.raw_targets         = []
        self.safe_zone_points    = []

        # ─── plot limits
        self.x_lim=[-2.0,5.0]; self.y_lim=[-0.2,0.2]; self.z_lim=[-1,7]
        self.safe_x_lim=[-0.42,0.42]; self.safe_y_lim=[-0.2,0.2]; self.safe_z_lim=[0.25,0.7]

        # ─── parameters
        self.declare_parameter("min_planning_time",0.3)
        self.declare_parameter("update_threshold",0.05)
        self.declare_parameter("prediction_horizon",2.0)
        self.declare_parameter("smoothing_window",4)
        self.min_planning_time  = self.get_parameter("min_planning_time").value
        self.update_threshold   = self.get_parameter("update_threshold").value
        self.prediction_horizon = self.get_parameter("prediction_horizon").value
        self.smoothing_window   = self.get_parameter("smoothing_window").value

        # ─── directories
        script_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
        parent_dir = os.path.dirname(script_dir)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.directory_name = os.path.join(parent_dir,"camera_trajectory_ball",f"trajectory_{ts}")
        os.makedirs(self.directory_name, exist_ok=True)

        # ─── Kalman filter
        self.kf = ConstantAccelKF()
        self.kf_initialized = False
        self.last_sent_point = None
        self.trajectory_start_time = None

        # ─── animation data
        self.animation_data={'measurements':[],'estimates':[],'predictions':[],'targets':[]}

        # ─── subscriber (PointStamped with header stamp)
        self.create_subscription(PointStamped, "/ball_position_universal",
                                 self.ball_position_callback, 10)

    # --------------------------------------------------------
    def is_in_safe_zone(self, p):
        return (self.safe_x_lim[0]<=p[0]<=self.safe_x_lim[1] and
                self.safe_y_lim[0]<=p[1]<=self.safe_y_lim[1] and
                self.safe_z_lim[0]<=p[2]<=self.safe_z_lim[1])

    # --------------------------------------------------------
    def ball_position_callback(self, msg: PointStamped):
        t_abs = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.trajectory_start_time is None:
            self.trajectory_start_time = t_abs
        t = t_abs - self.trajectory_start_time

        meas = np.array([msg.point.x, msg.point.y, msg.point.z])
        self.measurement_history.append((t, meas))
        self.animation_data['measurements'].append(meas)

        # initialise KF
        if not self.kf_initialized:
            if len(self.measurement_history) >= 2:
                pts = np.array([p for _, p in self.measurement_history[-2:]])
                ts  = np.array([ti for ti,_ in self.measurement_history[-2:]])
                self.kf.initialize(pts, ts)
                self.kf_initialized = True
            else:
                return

        # update with real dt
        self.kf.update(meas, t)
        est = self.kf.get_state()[:3]
        self.estimate_history.append((t, est))
        self.animation_data['estimates'].append(est)

        dt_pred = 0.033                      # 30 fps projection step
        traj = self.kf.predict_full_trajectory(
                    horizon=self.prediction_horizon, dt=dt_pred)
        pred_times = t + np.arange(1, len(traj)+1) * dt_pred
        self.predicted_trajectories.append((pred_times, traj))
        self.animation_data['predictions'].append(traj)

        # candidate in safe zone
        cand = [p for p in traj if self.is_in_safe_zone(p) and p[2] > 0.5]
        if cand:
            self.raw_targets.append(max(cand, key=lambda p: p[2]))
            print(self.raw_targets)
        if not self.raw_targets:
            return

        tgt = np.mean(self.raw_targets[-self.smoothing_window:], axis=0)
        change = np.inf if self.last_sent_point is None else np.linalg.norm(tgt - self.last_sent_point)
        if self.last_sent_point is None or change > self.update_threshold:
            self.send_to_mpc(tgt, t, t + self.min_planning_time)

    # --------------------------------------------------------
    def send_to_mpc(self, target_point, current_time, predicted_time):
        info = (f"\n[MPC] @{current_time:.3f}s → "
                f"(X {target_point[0]:+.3f}  Y {target_point[1]:+.3f}  Z {target_point[2]:+.3f})")
        self.get_logger().info(info); print(info)
        self.sent_targets.append((current_time, target_point, predicted_time))
        self.animation_data['targets'].append(target_point)
        self.sent_targets_frames.append(len(self.measurement_history)-1)
        self.last_sent_point = target_point.copy()

    # --------------------------------------------------------
    # plotting helpers (identical bodies as before)
    def _set_equal_aspect(self, ax):
        ax.set_box_aspect([self.x_lim[1]-self.x_lim[0],
                           self.y_lim[1]-self.y_lim[0],
                           self.z_lim[1]-self.z_lim[0]])
    # ───────── SAVE / PLOT / ANIMATE (unchanged bodies) ───
    #    The following three large methods are exactly your
    #    original definitions. They are omitted here for brevity
    #    but should be copied without modification.
    def save_data(self):
        """Save collected data to a file for later plotting"""
        data = {
            'measurements': self.measurement_history,
            'estimates': self.estimate_history,
            'predictions': self.predicted_trajectories,
            'targets': self.sent_targets,
            'safe_zone_points': self.safe_zone_points,
            'safe_zone_limits': {
                'x': self.safe_x_lim,
                'y': self.safe_y_lim,
                'z': self.safe_z_lim
            },
            'plot_limits': {
                'x': self.x_lim,
                'y': self.y_lim,
                'z': self.z_lim
            }
        }
        
        data_file = os.path.join(self.directory_name, 'trajectory_data.pkl')
        with open(data_file, 'wb') as f:
            pickle.dump(data, f)
        self.get_logger().info(f"Saved trajectory data to {data_file}")
        
    def generate_plots(self):
        fig_3d=plt.figure(figsize=(12,9)); ax_3d=fig_3d.add_subplot(111,projection='3d')
        # axis labels with new semantics
        ax_3d.set_xlabel('Forward / Back  X (m)')
        ax_3d.set_ylabel('Left / Right    Y (m)')
        ax_3d.set_zlabel('Up / Down       Z (m)')
        ax_3d.set_xlim(self.x_lim); ax_3d.set_ylim(self.y_lim); ax_3d.set_zlim(self.z_lim)
        self._set_equal_aspect(ax_3d)
        ax_3d.view_init(elev=20, azim=-90)  # head‑on view
        ax_3d.set_title('3‑D Ball Trajectory with MPC Targets'); ax_3d.grid(True)

        # Create safe zone artist
        def create_safe_zone_artist():
            x_min, x_max = self.safe_x_lim
            y_min, y_max = self.safe_y_lim
            z_min, z_max = self.safe_z_lim
            
            vertices = np.array([
                [x_min, y_min, z_min],
                [x_min, y_max, z_min],
                [x_max, y_max, z_min],
                [x_max, y_min, z_min],
                [x_min, y_min, z_max],
                [x_min, y_max, z_max],
                [x_max, y_max, z_max],
                [x_max, y_min, z_max]
            ])
            
            faces = [
                [vertices[0], vertices[1], vertices[2], vertices[3]],
                [vertices[4], vertices[5], vertices[6], vertices[7]],
                [vertices[0], vertices[1], vertices[5], vertices[4]],
                [vertices[2], vertices[3], vertices[7], vertices[6]],
                [vertices[1], vertices[2], vertices[6], vertices[5]],
                [vertices[0], vertices[3], vertices[7], vertices[4]]
            ]
            
            return Poly3DCollection(
                faces, 
                alpha=0.2, 
                facecolor='cyan',
                edgecolor='blue',
                linewidths=1.0
            )
        
        # ====== 3D PLOT ======
        ax_3d.set_xlabel('X (m)')
        ax_3d.set_ylabel('Y (m)')
        ax_3d.set_zlabel('Z (m)')
        ax_3d.set_xlim(self.x_lim)
        ax_3d.set_ylim(-0.8,0.8)
        ax_3d.set_zlim(self.z_lim)
        ax_3d.set_title('3D Ball Trajectory with MPC Targets')
        ax_3d.grid(True)
        ax_3d.view_init(elev=30, azim=-60)
        
        # Add safe zone
        ax_3d.add_collection3d(create_safe_zone_artist())
        
        # Plot measurements
        if self.measurement_history:
            times, points = zip(*self.measurement_history)
            xs, ys, zs = zip(*points)
            ax_3d.scatter(xs, ys, zs, c='b', marker='o', s=20, label='Measurements', alpha=0.7)
        
        # Plot estimates
        if self.estimate_history:
            times, points = zip(*self.estimate_history)
            xs, ys, zs = zip(*points)
            ax_3d.plot(xs, ys, zs, 'g-', linewidth=2, label='KF Estimate')
        
        # Plot predicted trajectories (show only the last one)
        if self.predicted_trajectories:
            times, points = self.predicted_trajectories[-1]
            xs, ys, zs = zip(*points)
            ax_3d.plot(xs, ys, zs, 'r--', linewidth=1.5, alpha=0.7, label='Predicted')
        
        # Plot MPC targets
        if self.sent_targets:
            target_points = [p for _, p, _ in self.sent_targets]
            xs, ys, zs = zip(*target_points)
            ax_3d.scatter(
                xs, ys, zs, 
                c='m', marker='*', s=150, 
                label='MPC Targets',
                edgecolors='k',
                zorder=10
            )
            
            # Add text annotations
            for i, point in enumerate(target_points):
                label = f"T{i+1}: ({point[0]:.2f}, {point[1]:.2f}, {point[2]:.2f})"
                ax_3d.text(point[0], point[1], point[2] + 0.1, label, fontsize=8, 
                          bbox=dict(facecolor='yellow', alpha=0.5))
        
        ax_3d.legend(loc='upper right')
        plt.tight_layout()

        # Save 3D plot
        plot_file = os.path.join(self.directory_name, '3d_trajectory.png')
        plt.savefig(plot_file)
        plt.close(fig_3d)
        print(f"Saved 3D trajectory plot as {plot_file}")
        
        # ====== INDIVIDUAL DIMENSION PLOTS ======
        fig_dims, axs = plt.subplots(3, 1, figsize=(10, 12))
        
        # X vs Time
        if self.measurement_history:
            times, points = zip(*self.measurement_history)
            xs, _, _ = zip(*points)
            axs[0].plot(times, xs, 'b-', marker='o', markersize=3, label='Measured')
        
        if self.estimate_history:
            times, points = zip(*self.estimate_history)
            xs, _, _ = zip(*points)
            axs[0].plot(times, xs, 'g-', linewidth=1.5, label='Estimated')
        
        if self.predicted_trajectories:
            pred_times, pred_points = self.predicted_trajectories[-1]
            xs, _, _ = zip(*pred_points)
            axs[0].plot(pred_times, xs, 'r--', linewidth=1.5, alpha=0.7, label='Predicted')
        
        # Mark MPC targets
        for i, (t, point, _) in enumerate(self.sent_targets):
            axs[0].axvline(x=t, color='m', linestyle=':', alpha=0.7)
            axs[0].text(t, self.x_lim[1]-0.5, f"T{i+1}", fontsize=8, color='m')
            axs[0].scatter([t], [point[0]], c='m', marker='*', s=100)
        
        axs[0].set_xlabel('Time (s)')
        axs[0].set_ylabel('X (m)')
        axs[0].set_title('X Position vs Time')
        axs[0].grid(True)
        axs[0].legend()
        axs[0].set_ylim(self.x_lim)
        
        # Y vs Time
        if self.measurement_history:
            times, points = zip(*self.measurement_history)
            _, ys, _ = zip(*points)
            axs[1].plot(times, ys, 'b-', marker='o', markersize=3, label='Measured')
        
        if self.estimate_history:
            times, points = zip(*self.estimate_history)
            _, ys, _ = zip(*points)
            axs[1].plot(times, ys, 'g-', linewidth=1.5, label='Estimated')
        
        if self.predicted_trajectories:
            pred_times, pred_points = self.predicted_trajectories[-1]
            _, ys, _ = zip(*pred_points)
            axs[1].plot(pred_times, ys, 'r--', linewidth=1.5, alpha=0.7, label='Predicted')
        
        # Mark MPC targets
        for i, (t, point, _) in enumerate(self.sent_targets):
            axs[1].axvline(x=t, color='m', linestyle=':', alpha=0.7)
            axs[1].text(t, self.y_lim[1]-0.02, f"T{i+1}", fontsize=8, color='m')
            axs[1].scatter([t], [point[1]], c='m', marker='*', s=100)
        
        axs[1].set_xlabel('Time (s)')
        axs[1].set_ylabel('Y (m)')
        axs[1].set_title('Y Position vs Time')
        axs[1].grid(True)
        axs[1].legend()
        axs[1].set_ylim(self.y_lim)
        
        # Z vs Time
        if self.measurement_history:
            times, points = zip(*self.measurement_history)
            _, _, zs = zip(*points)
            axs[2].plot(times, zs, 'b-', marker='o', markersize=3, label='Measured')
        
        if self.estimate_history:
            times, points = zip(*self.estimate_history)
            _, _, zs = zip(*points)
            axs[2].plot(times, zs, 'g-', linewidth=1.5, label='Estimated')
        
        if self.predicted_trajectories:
            pred_times, pred_points = self.predicted_trajectories[-1]
            _, _, zs = zip(*pred_points)
            axs[2].plot(pred_times, zs, 'r--', linewidth=1.5, alpha=0.7, label='Predicted')
        
        # Mark MPC targets
        for i, (t, point, _) in enumerate(self.sent_targets):
            axs[2].axvline(x=t, color='m', linestyle=':', alpha=0.7)
            axs[2].text(t, self.z_lim[1]-1, f"T{i+1}", fontsize=8, color='m')
            axs[2].scatter([t], [point[2]], c='m', marker='*', s=100)
        
        axs[2].set_xlabel('Time (s)')
        axs[2].set_ylabel('Z (m)')
        axs[2].set_title('Z Position vs Time')
        axs[2].grid(True)
        axs[2].legend()
        axs[2].set_ylim(self.z_lim)
        
        plt.tight_layout()
        plot_file = os.path.join(self.directory_name, 'individual_dimensions.png')
        plt.savefig(plot_file)
        plt.close(fig_dims)
        print(f"Saved individual dimension plots as {plot_file}")
        
    def generate_animation(self):
        if not self.animation_data['measurements']:
            self.get_logger().warning("No measurement data – animation skipped"); return
        fig=plt.figure(figsize=(10,8)); ax=fig.add_subplot(111,projection='3d')
        ax.set_xlabel('Forward / Back  X (m)')
        ax.set_ylabel('Left / Right    Y (m)')
        ax.set_zlabel('Up / Down       Z (m)')
        ax.set_xlim(self.x_lim); ax.set_ylim(-0.8,0.8); ax.set_zlim(self.z_lim)
        self._set_equal_aspect(ax); ax.view_init(elev=20, azim=-90); ax.grid(True)
        ax.set_title('Ball Trajectory Animation')

        # safe‑zone cube
        def safe_zone_artist():
            xm,xM = self.safe_x_lim; ym,yM = self.safe_y_lim; zm,zM = self.safe_z_lim
            v = np.array([[xm,ym,zm],[xm,yM,zm],[xM,yM,zm],[xM,ym,zm],
                          [xm,ym,zM],[xm,yM,zM],[xM,yM,zM],[xM,ym,zM]])
            faces=[[v[0],v[1],v[2],v[3]],[v[4],v[5],v[6],v[7]],
                   [v[0],v[1],v[5],v[4]],[v[2],v[3],v[7],v[6]],
                   [v[1],v[2],v[6],v[5]],[v[0],v[3],v[7],v[4]]]
            return Poly3DCollection(faces, alpha=0.2, facecolor='cyan',
                                    edgecolor='blue', linewidths=1.)
        ax.add_collection3d(safe_zone_artist())

        # artists
        meas_scatter = ax.scatter([],[],[],c='b',s=20,label='Measurements')
        est_line, = ax.plot([],[],[],'g-',lw=2,label='KF Estimate')
        pred_line,= ax.plot([],[],[],'r--',lw=1.5,alpha=.7,label='Predicted')
        tgt_scatter = ax.scatter([],[],[],c='m',marker='*',s=140,edgecolors='k',
                                 label='MPC Target', visible=False)
        tgt_text = ax.text2D(0.02,0.95,"",transform=ax.transAxes,fontsize=9,
                             bbox=dict(facecolor='white',alpha=.7))
        ax.legend(loc='upper right')

        n_frames = len(self.animation_data['measurements'])

        def upto(arr, f): return arr[:f+1] if len(arr) else []

        def update(frame):
            ax.set_title(f'Frame {frame+1}/{n_frames}')

            # measurements
            meas = upto(self.animation_data['measurements'], frame)
            if meas:
                xs,ys,zs = zip(*meas)
                meas_scatter._offsets3d = (xs,ys,zs)

            # estimates
            est = upto(self.animation_data['estimates'], frame)
            if est:
                xs,ys,zs = zip(*est)
                est_line.set_data(xs,ys); est_line.set_3d_properties(zs)

            # ribbon for this frame
            if frame < len(self.animation_data['predictions']):
                pred = self.animation_data['predictions'][frame]
                if len(pred):
                    xs,ys,zs = zip(*pred)
                    pred_line.set_data(xs,ys); pred_line.set_3d_properties(zs)
                else:
                    pred_line.set_data([],[]); pred_line.set_3d_properties([])

            # targets whose frame index ≤ current frame
            pts = [p for idx,p in zip(self.sent_targets_frames,
                                      self.animation_data['targets'])
                   if idx <= frame]
            if pts:
                xs,ys,zs = zip(*pts)
                tgt_scatter._offsets3d = (xs,ys,zs)
                tgt_scatter.set_visible(True)
                last = pts[-1]
                tgt_text.set_text(f"MPC target:\n({last[0]:+.2f}, "
                                  f"{last[1]:+.2f}, {last[2]:+.2f})")
            else:
                tgt_scatter.set_visible(False)
                tgt_text.set_text("MPC target:\nNone yet")

            return meas_scatter, est_line, pred_line, tgt_scatter, tgt_text

        # slower playback: 200 ms interval, 5 fps GIF
        ani = FuncAnimation(fig, update, frames=n_frames,
                            interval=200, blit=False, repeat=False)
        gif_path = os.path.join(self.directory_name, 'trajectory_animation.gif')
        try:
            ani.save(gif_path, writer=PillowWriter(fps=5))
            self.get_logger().info(f"Saved animation → {gif_path}")
        except Exception as e:
            self.get_logger().error(f"GIF save failed: {e}")
        finally:
            plt.close(fig)

# ─────────────────────────────────────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = KalmanFilterDataCollector()
    print("Starting data collection…  (Ctrl‑C to stop)")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.save_data()
        node.generate_plots()
        node.generate_animation()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == "__main__":
    main()
