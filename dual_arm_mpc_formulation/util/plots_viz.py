# plot_payload_compact.py
import os, sys, pickle, argparse, datetime
import numpy as np
import matplotlib.pyplot as plt

# --- Defaults if not present in pickle ---
DEFAULT_PANDA_POS_LIMITS = np.array([
    [-2.8973,  2.8973], [-1.7628,  1.7628], [-2.8973,  2.8973],
    [-3.0718, -0.0698], [-2.8973,  2.8973], [-0.0175,  3.7525],
    [-2.8973,  2.8973],
])
DEFAULT_PANDA_VEL_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.610, 2.610, 2.610])

# --- Styles ---
TRK_LINE = dict(color="blue", linewidth=2.2)
REF_SCAT = dict(color="red", marker="o", s=18, linewidths=0.0)
LABEL_KW  = dict(fontsize=14, fontweight="bold")
GRID_KW   = dict(alpha=0.3)
VLINE_KW  = dict(linestyle=":", alpha=0.7)
HLIM_KW   = dict(linestyle=":", linewidth=2.2)

def _draw_pos_limits(ax, j, lims):
    ax.axhline(lims[j, 0], **HLIM_KW)
    ax.axhline(lims[j, 1], **HLIM_KW)

def _draw_vel_limits(ax, j, vmaxs):
    vmax = float(vmaxs[j])
    ax.axhline(-vmax, **HLIM_KW)
    ax.axhline( vmax, **HLIM_KW)

def _format_stamp(created_at):
    try:
        if isinstance(created_at, (int, float, np.integer, np.floating)):
            return datetime.datetime.fromtimestamp(float(created_at)).strftime("%Y%m%d_%H%M%S")
    except Exception:
        pass
    if isinstance(created_at, str):
        s = created_at.replace("Z","+00:00")
        try:
            dt = datetime.datetime.fromisoformat(s)
            if dt.tzinfo: dt = dt.astimezone()
            return dt.strftime("%Y%m%d_%H%M%S")
        except Exception:
            pass
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def quat_to_rpy_zyx(q):
    """
    Convert quaternion(s) to Euler ZYX (yaw, pitch, roll) in radians.
    q: (...,4) with components [qx,qy,qz,qw]
    Returns array (...,3): [roll, pitch, yaw]
    """
    q = np.asarray(q, dtype=float)
    x, y, z, w = q[...,0], q[...,1], q[...,2], q[...,3]

    # normalize to be safe
    norm = np.sqrt(x*x + y*y + z*z + w*w) + 1e-12
    x, y, z, w = x/norm, y/norm, z/norm, w/norm

    # roll (x)
    sinr_cosp = 2*(w*x + y*z)
    cosr_cosp = 1 - 2*(x*x + y*y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # pitch (y)
    sinp = 2*(w*y - z*x)
    pitch = np.where(np.abs(sinp) >= 1, np.sign(sinp)*np.pi/2, np.arcsin(sinp))

    # yaw (z)
    siny_cosp = 2*(w*z + x*y)
    cosy_cosp = 1 - 2*(y*y + z*z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    # return roll, pitch, yaw
    return np.stack([roll, pitch, yaw], axis=-1)

def main():
    # --- Compact sizing & styles used locally in this function ---
    FIGSIZE_STATES = (12, 3.0)   # 1x4 grid per joint
    FIGSIZE_SINGLE = (7, 2.6)    # single-axis figures
    SAVE_DPI = 150
    LABEL_KW_LOCAL = dict(fontsize=10, fontweight="bold")
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": SAVE_DPI})

    p = argparse.ArgumentParser()
    p.add_argument("pickle_path")
    p.add_argument("--save", action="store_true", help="Save plots to ./plots/<stamp>/ (default: False)")
    args = p.parse_args()

    with open(args.pickle_path, "rb") as f:
        payload = pickle.load(f)
    if isinstance(payload, dict) and "created_at" not in payload and "payload" in payload:
        payload = payload["payload"]

    # --- Data ---
    times_positions = np.asarray(payload["times_positions"]).ravel()
    times_points    = np.asarray(payload["times_points"]).ravel()

    posL = np.asarray(payload["positions_left"])
    posR = np.asarray(payload["positions_right"])
    velL = np.asarray(payload["velocities_left"])
    velR = np.asarray(payload["velocities_right"])
    
    refPosL = np.asarray(payload["ref_positions_left"])
    refPosR = np.asarray(payload["ref_positions_right"])
    refVelL = np.asarray(payload["ref_velocities_left"])
    refVelR = np.asarray(payload["ref_velocities_right"])
    
    POS_PAD_FRAC = float(payload.get("pos_zoom_pad_frac", 0.1))  # 10% of data span
    POS_MIN_PAD  = float(payload.get("pos_zoom_min_pad", 0.1))   # absolute min padding (rad)

    def _set_pos_ylim(ax, y_trk, y_ref, pad_frac=POS_PAD_FRAC, min_pad=POS_MIN_PAD):
        y_trk = np.asarray(y_trk).ravel()
        y_ref = np.asarray(y_ref).ravel()
        y_all = np.concatenate([y_trk, y_ref])
        y_all = y_all[np.isfinite(y_all)]
        if y_all.size == 0:
            return
        ymin, ymax = float(np.min(y_all)), float(np.max(y_all))
        span = max(ymax - ymin, 1e-9)
        pad = max(pad_frac * span, min_pad)
        ax.set_ylim(ymin - pad, ymax + pad)

    # --- Ensure reference trajectories start exactly at the first tracked time ---
    if times_positions.size:
        t0 = float(times_positions[0])
        Ts = float(payload.get("ref_dt", 0.04))  # sampling period (s), default 0.04
    
        def _prepend_first(meas_arr, ref_arr):
            ref_arr = np.asarray(ref_arr)
            meas0 = np.asarray(meas_arr[0:1, :])  # shape (1, n_joints)
            if ref_arr.size == 0:
                return meas0.copy()
            if ref_arr.ndim == 1:
                ref_arr = ref_arr.reshape(1, -1)
            return np.vstack([meas0, ref_arr])
    
        # Prepend the first measured pos/vel to each reference
        refPosL = _prepend_first(posL, refPosL)
        refPosR = _prepend_first(posR, refPosR)
        refVelL = _prepend_first(velL, refVelL)
        refVelR = _prepend_first(velR, refVelR)
    
        # Regenerate reference timestamps so the first is t0, then t0+Ts, ...
        n_ref = refPosL.shape[0]
        times_points = t0 + Ts * np.arange(n_ref, dtype=float)
    
    # panda_pos_limits = np.asarray(payload.get("panda_pos_limits", DEFAULT_PANDA_POS_LIMITS))
    panda_vel_max = np.asarray(payload.get("panda_vel_max", DEFAULT_PANDA_VEL_MAX))
    system_delay  = float(payload.get("system_delay", 0.0))
    
    # --- Print final joint tracking error (position) for each joint ---

    print(refPosL[-1])
    final_err_L = np.subtract(posL[-1],refPosL[-1])
    final_err_R = np.subtract(posR[-1],refPosR[-1])
    print("Final joint tracking error [rad] - Left:", final_err_L)
    print("Final joint tracking error [rad] - Right:", final_err_R)




    # Object pose & EE distance (optional)
    obj_meas = np.asarray(payload.get("object_pose_measured_left", []))  # (N,7): [px,py,pz,qx,qy,qz,qw]
    obj_ref  = np.asarray(payload.get("object_pose_reference_left", [])) # (M,7)
    ee_dist  = np.asarray(payload.get("ee_distance_measured", []))

    # Out dir (only if saving)
    out_dir = None
    if args.save:
        stamp = _format_stamp(payload.get("created_at"))
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", stamp)
        os.makedirs(out_dir, exist_ok=True)

    # ===================== JOINT STATES (4 subplots per joint) =====================
    n_joints = min(7, posL.shape[1], posR.shape[1], velL.shape[1], velR.shape[1])

    for j in range(n_joints):
        fig, axs = plt.subplots(1, 4, figsize=FIGSIZE_STATES, constrained_layout=True)
        is_last = (j == n_joints - 1)

        # Only for first joint: tiny titles "Left"/"Right" on all four subplots
        if j == 0:
            axs[0].set_title("Left", fontsize=11, fontweight="bold")
            axs[1].set_title("Right", fontsize=11, fontweight="bold")
            axs[2].set_title("Left", fontsize=11, fontweight="bold")
            axs[3].set_title("Right", fontsize=11, fontweight="bold")

        # Left Position
        ax = axs[0]
        ax.plot(times_positions, posL[:, j], **TRK_LINE)
        ax.scatter(times_points, refPosL[:, j], **REF_SCAT)
        if len(times_points): ax.axvline(system_delay, **VLINE_KW)
        _set_pos_ylim(ax, posL[:, j], refPosL[:, j])  # <-- zoom-out here
        ax.set_ylabel(f"Joint {j+1} Position", **LABEL_KW_LOCAL)
        ax.grid(**GRID_KW); ax.tick_params(labelsize=9)

        # Right Position
        ax = axs[1]
        ax.plot(times_positions, posR[:, j], **TRK_LINE)
        ax.scatter(times_points, refPosR[:, j], **REF_SCAT)
        if len(times_points): ax.axvline(system_delay, **VLINE_KW)
        _set_pos_ylim(ax, posR[:, j], refPosR[:, j])  # <-- zoom-out here
        ax.grid(**GRID_KW); ax.tick_params(labelsize=9)

        # Left Velocity
        ax = axs[2]
        ax.plot(times_positions, velL[:, j], **TRK_LINE)
        ax.scatter(times_points, refVelL[:, j], **REF_SCAT)
        if len(times_points): ax.axvline(system_delay, **VLINE_KW)
        _draw_vel_limits(ax, j, panda_vel_max)
        ax.set_ylabel(f"Joint {j+1} Velocity", **LABEL_KW_LOCAL)
        ax.grid(**GRID_KW); ax.tick_params(labelsize=9)

        # Right Velocity
        ax = axs[3]
        ax.plot(times_positions, velR[:, j], **TRK_LINE)
        ax.scatter(times_points, refVelR[:, j], **REF_SCAT)
        if len(times_points): ax.axvline(system_delay, **VLINE_KW)
        _draw_vel_limits(ax, j, panda_vel_max)
        ax.grid(**GRID_KW); ax.tick_params(labelsize=9)

        # Add ONE shared time label only on the last joint figure
        if is_last:
            fig.supxlabel("Time (s)", **LABEL_KW_LOCAL)

        # y-limits padding (velocities)
        vmax = float(panda_vel_max[j])
        ymin_v = min(-vmax, np.nanmin([velL[:, j], velR[:, j]]))
        ymax_v = max( vmax, np.nanmax([velL[:, j], velR[:, j]]))
        margin_v = 0.05 * (ymax_v - ymin_v + 1e-9)
        axs[2].set_ylim(ymin_v - margin_v, ymax_v + margin_v)
        axs[3].set_ylim(ymin_v - margin_v, ymax_v + margin_v)

        if out_dir:
            fig.savefig(os.path.join(out_dir, f"joint{j+1}_states.png"),
                        dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.05)

    # ===================== OBJECT POSE: position (x,y,z) + Euler (roll,pitch,yaw) =====================
    if obj_meas.size and obj_ref.size:
        # Use each series' own timestamps
        n_ref = min(obj_ref.shape[0], times_points.size)
        t_ref = times_points[:n_ref]
        obj_ref = obj_ref[:n_ref, :]

        final_pos_err = np.linalg.norm(obj_meas[-1] - obj_ref[-1])
        final_pos_err_norm = np.linalg.norm(obj_meas[-1][0:3] - obj_ref[-1][0:3])
        final_ori_err_rad = np.linalg.norm(obj_meas[-1][3:7] - obj_ref[-1][3:7])
            # Print pose tracking stats
        print("=== Cartesian Pose Tracking ===")
        print(f"Final pose error [m]: {final_pos_err}")
        print(f"Final position error norm [m]: {final_pos_err_norm:.6f}")
        print(f"Final orientation error [rad]: {final_ori_err_rad:.6f} ({np.degrees(final_ori_err_rad):.3f} deg)")
        print(f"Final individual position error [m]: {obj_meas[-1][0:3] - obj_ref[-1][0:3]}")
        print(f"Final individual orientation error [m]: {obj_meas[-1][3:7] - obj_ref[-1][3:7]}")
        # Positions
        pos_labels = ["x (m)", "y (m)", "z (m)"]
        for k, lab in enumerate(pos_labels):
            fig = plt.figure(figsize=FIGSIZE_SINGLE)
            ax = fig.add_subplot(1,1,1)
            ax.plot(times_positions, obj_meas[:, k], **TRK_LINE)
            ax.scatter(t_ref, obj_ref[:, k], **REF_SCAT)
            ax.set_xlabel("Time (s)", **LABEL_KW_LOCAL); ax.set_ylabel(lab, **LABEL_KW_LOCAL)
            ax.grid(**GRID_KW); ax.tick_params(labelsize=9)
            if out_dir:
                fig.savefig(os.path.join(out_dir, f"object_pos_{lab[0]}.png"),
                            dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.05)

        # Euler angles from quaternions (ZYX → roll, pitch, yaw)
        meas_rpy = quat_to_rpy_zyx(obj_meas[:, 3:7])   # (N,3) [r,p,y]
        ref_rpy  = quat_to_rpy_zyx(obj_ref[:, 3:7])    # (M,3)
        euler_labels = ["roll (rad)", "pitch (rad)", "yaw (rad)"]
        for k, lab in enumerate(euler_labels):
            fig = plt.figure(figsize=FIGSIZE_SINGLE)
            ax = fig.add_subplot(1,1,1)
            ax.plot(times_positions, meas_rpy[:, k], **TRK_LINE)
            ax.scatter(t_ref, ref_rpy[:, k], **REF_SCAT)
            ax.set_xlabel("Time (s)", **LABEL_KW_LOCAL); ax.set_ylabel(lab, **LABEL_KW_LOCAL)
            ax.grid(**GRID_KW); ax.tick_params(labelsize=9)
            if out_dir:
                fig.savefig(os.path.join(out_dir, f"object_euler_{['r','p','y'][k]}.png"),
                            dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.05)

    # ===================== EE DISTANCE (measured only) =====================
    if ee_dist.size:
        init_norm = ee_dist[0]
        max_norm = np.max(ee_dist)
        min_norm = np.min(ee_dist)
        max_norm_d = np.abs(max_norm - init_norm)
        min_norm_d = np.abs(min_norm - init_norm)
        max_norm_dev = max(max_norm_d,min_norm_d)
        avg_norm_dev = np.abs(np.mean(ee_dist) - init_norm)
        print(f"Max and avg norm deviation [m]: {max_norm_dev:.6f} | Avg: {avg_norm_dev:.6f}")
        fig = plt.figure(figsize=FIGSIZE_SINGLE)
        ax = fig.add_subplot(1,1,1)
        ax.plot(times_positions, ee_dist, **TRK_LINE)
        ax.set_xlabel("Time (s)", **LABEL_KW_LOCAL); ax.set_ylabel("EE distance (m)", **LABEL_KW_LOCAL)
        ax.grid(**GRID_KW); ax.tick_params(labelsize=9)
        if out_dir:
            fig.savefig(os.path.join(out_dir, "ee_distance.png"),
                        dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.05)

    if out_dir:
        print(f"Saved plots to: {out_dir}")
    plt.show()



if __name__ == "__main__":
    main()