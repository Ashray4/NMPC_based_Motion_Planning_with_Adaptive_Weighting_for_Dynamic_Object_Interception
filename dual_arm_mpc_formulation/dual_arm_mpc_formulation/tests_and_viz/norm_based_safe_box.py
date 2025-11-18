import numpy as np
import matplotlib.pyplot as plt

def is_inside_clipped_sphere(point, center, radius=0.3, y_min=-0.15, y_max=0.15):
    point = np.array(point, dtype=float)
    center = np.array(center, dtype=float)
    return (np.linalg.norm(point - center) <= radius) and (y_min <= point[1] <= y_max)

def plot_clipped_sphere(center=(0.1, 0.0, 0.6), r=0.3, y_min=-0.15, y_max=0.15):
    center = np.asarray(center, dtype=float)

    # Sphere parametric grid
    phi = np.linspace(0, np.pi, 80)
    theta = np.linspace(0, 2*np.pi, 160)
    phi_grid, theta_grid = np.meshgrid(phi, theta)

    X = center[0] + r * np.sin(phi_grid) * np.cos(theta_grid)
    Y = center[1] + r * np.sin(phi_grid) * np.sin(theta_grid)
    Z = center[2] + r * np.cos(phi_grid)

    # Mask outside y range
    mask = (Y < y_min) | (Y > y_max)
    X_masked, Y_masked, Z_masked = X.copy(), Y.copy(), Z.copy()
    X_masked[mask] = np.nan
    Y_masked[mask] = np.nan
    Z_masked[mask] = np.nan

    # Extract valid points for extreme detection
    valid_points = np.column_stack((X[~mask], Y[~mask], Z[~mask]))

    # Find four extreme points in x/z plane (north, south, east, west)
    east  = valid_points[np.argmax(valid_points[:,0])]
    west  = valid_points[np.argmin(valid_points[:,0])]
    north = valid_points[np.argmax(valid_points[:,2])]
    south = valid_points[np.argmin(valid_points[:,2])]

    print("Extreme points within clipped sphere:")
    print("  East (max x):", east)
    print("  West (min x):", west)
    print("  North (max z):", north)
    print("  South (min z):", south)

    # Plot
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X_masked, Y_masked, Z_masked, alpha=0.35, edgecolor='none')
    ax.scatter(*center, s=60, color='red', label='Center')

    # Mark extreme points
    extremes = [east, west, north, south]
    for pt in extremes:
        ax.scatter(*pt, s=50, color='black')
        ax.text(*pt, f"{tuple(np.round(pt, 2))}", fontsize=8)

    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title(f'Sphere (r={r}) clipped to y ∈ [{y_min}, {y_max}]')
    ax.legend()

    # Equal scaling
    def set_equal_3d(ax):
        xr = ax.get_xlim3d(); yr = ax.get_ylim3d(); zr = ax.get_zlim3d()
        r0 = max(xr[1]-xr[0], yr[1]-yr[0], zr[1]-zr[0])
        cx = np.mean(xr); cy = np.mean(yr); cz = np.mean(zr)
        ax.set_xlim3d(cx - r0/2, cx + r0/2)
        ax.set_ylim3d(cy - r0/2, cy + r0/2)
        ax.set_zlim3d(cz - r0/2, cz + r0/2)
    set_equal_3d(ax)

    plt.show()

# Example
if __name__ == "__main__":
    center_point = (0.0, 0.0, 0.6)
    print(is_inside_clipped_sphere((0.3, 0.12, 0.55), center_point))
    plot_clipped_sphere(center=center_point, r=0.25, y_min=-0.15, y_max=0.15)
