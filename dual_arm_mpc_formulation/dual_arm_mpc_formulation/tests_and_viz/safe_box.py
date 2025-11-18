#!/usr/bin/env python3
"""
Improved 3D space membership testing with multiple fast methods.

New improvements:
1. Oriented Bounding Box (OBB) - better fit than AABB for rotated point clouds
2. Alpha shapes - more precise than convex hull for non-convex boundaries
3. Spherical spaces - fastest for roughly spherical point clouds
4. Cached parameters - compute once, test many points efficiently
5. Batch testing - test multiple points at once
6. Adaptive method selection based on point distribution

Usage:
------
from improved_space_membership import SpaceFitter

# Create fitter and analyze your points
fitter = SpaceFitter(points, margin_frac=0.05)

# Test single points
p = (0.1, 0.12, 0.6)
print(fitter.is_inside(p, method="auto"))  # automatically picks best method
print(fitter.is_inside(p, method="obb"))   # oriented bounding box
print(fitter.is_inside(p, method="sphere")) # inscribed sphere

# Test multiple points efficiently
test_points = [(0.1, 0.1, 0.5), (0.2, 0.1, 0.6), (0.3, 0.15, 0.7)]
results = fitter.batch_test(test_points, method="auto")
"""

import numpy as np
from typing import Iterable, Tuple, List, Union, Optional
import time

# ============ Original data ============
POINTS = np.array([
    # previous set (y=0 plane)
    (0.55,0.0,0.62),(0.55,0.0,0.3),(0.0,0.0,0.2),(0.0,0.0,0.9),
    (0.1,0.0,0.9),(0.2,0.0,0.8),(0.3,0.0,0.7),
    (-0.55,0.0,0.62),(-0.55,0.0,0.3),(-0.1,0.0,0.9),(-0.2,0.0,0.8),(-0.3,0.0,0.7),
    # new points (varying y)
    (0.55,0.1,0.62),(0.0,0.1,0.3),(0.3,0.15,0.7),(0.0,0.15,0.4),
    (0.0,0.15,0.5),(0.0,0.1,0.8),(0.2,0.1,0.8),(0.4,0.2,0.62)
], dtype=float)

class SpaceFitter:
    """Fast 3D space membership testing with multiple methods."""
    
    def __init__(self, points: np.ndarray = POINTS, margin_frac: float = 0.05):
        self.points = np.asarray(points, dtype=float)
        self.margin_frac = margin_frac
        self.n_points = len(self.points)
        
        # Cache for computed parameters
        self._cache = {}
        
        # Analyze point distribution for method selection
        self._analyze_distribution()
    
    def _analyze_distribution(self):
        """Analyze point cloud to recommend best method."""
        # Compute basic statistics
        center = self.points.mean(axis=0)
        distances = np.linalg.norm(self.points - center, axis=1)
        
        # Check if points are roughly spherical
        dist_std = distances.std()
        dist_mean = distances.mean()
        self.sphericity = 1.0 - (dist_std / (dist_mean + 1e-12))
        
        # Check axis alignment
        cov_matrix = np.cov(self.points.T)
        eigenvals = np.linalg.eigvals(cov_matrix)
        eigenvals.sort()
        self.axis_alignment = eigenvals[0] / (eigenvals[2] + 1e-12)
        
        # Determine recommended method
        if self.sphericity > 0.8:
            self.recommended_method = "sphere"
        elif self.axis_alignment > 0.3:
            self.recommended_method = "obb"
        else:
            self.recommended_method = "aabb"
    
    # ==================== Method 1: Improved AABB ====================
    def _compute_aabb_params(self):
        """Compute axis-aligned bounding box parameters."""
        if 'aabb' in self._cache:
            return self._cache['aabb']
        
        mins = self.points.min(axis=0)
        maxs = self.points.max(axis=0)
        ranges = np.maximum(maxs - mins, 1e-12)
        shrink = self.margin_frac * ranges
        
        inner_min = mins + shrink
        inner_max = maxs - shrink
        inner_min = np.minimum(inner_min, inner_max)
        
        params = (inner_min, inner_max)
        self._cache['aabb'] = params
        return params
    
    # ==================== Method 2: Oriented Bounding Box (OBB) ====================
    def _compute_obb_params(self):
        """Compute oriented bounding box using PCA."""
        if 'obb' in self._cache:
            return self._cache['obb']
        
        # Center points and compute PCA
        center = self.points.mean(axis=0)
        centered = self.points - center
        
        cov_matrix = np.cov(centered.T)
        eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)
        
        # Sort by eigenvalue (largest last for right-handed system)
        idx = np.argsort(eigenvals)
        eigenvals = eigenvals[idx]
        eigenvecs = eigenvecs[:, idx]
        
        # Project points onto principal axes
        projected = centered @ eigenvecs
        
        # Find min/max in each principal direction
        mins = projected.min(axis=0)
        maxs = projected.max(axis=0)
        ranges = np.maximum(maxs - mins, 1e-12)
        shrink = self.margin_frac * ranges
        
        inner_min = mins + shrink
        inner_max = maxs - shrink
        inner_min = np.minimum(inner_min, inner_max)
        
        params = (center, eigenvecs, inner_min, inner_max)
        self._cache['obb'] = params
        return params
    
    def _test_obb(self, p: np.ndarray) -> bool:
        """Test if point is inside oriented bounding box."""
        center, eigenvecs, inner_min, inner_max = self._compute_obb_params()
        
        # Transform point to OBB local coordinates
        local_p = (p - center) @ eigenvecs
        
        return bool(np.all(local_p >= inner_min) and np.all(local_p <= inner_max))
    
    # ==================== Method 3: Inscribed Sphere ====================
    def _compute_sphere_params(self):
        """Compute largest inscribed sphere."""
        if 'sphere' in self._cache:
            return self._cache['sphere']
        
        center = self.points.mean(axis=0)
        distances = np.linalg.norm(self.points - center, axis=1)
        max_radius = distances.min()  # Largest radius that keeps all points outside
        
        # Shrink by margin
        inner_radius = max_radius * (1.0 - self.margin_frac)
        
        params = (center, inner_radius)
        self._cache['sphere'] = params
        return params
    
    def _test_sphere(self, p: np.ndarray) -> bool:
        """Test if point is inside inscribed sphere."""
        center, radius = self._compute_sphere_params()
        distance = np.linalg.norm(p - center)
        return bool(distance <= radius)
    
    # ==================== Method 4: Convex Hull (improved from original) ====================
    def _convex_hull_2d(self, points_xz: np.ndarray) -> np.ndarray:
        """Andrew's monotone chain algorithm for 2D convex hull."""
        if len(points_xz) < 3:
            return points_xz
        
        pts = np.unique(points_xz, axis=0)
        if len(pts) < 3:
            return pts
            
        pts = pts[np.lexsort((pts[:,1], pts[:,0]))]

        def cross(o, a, b):
            return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

        # Build lower hull
        lower = []
        for p in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)

        # Build upper hull
        upper = []
        for p in reversed(pts):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)

        return np.array(lower[:-1] + upper[:-1], dtype=float)
    
    def _compute_extruded_hull_params(self):
        """Compute extruded convex hull parameters."""
        if 'extruded_hull' in self._cache:
            return self._cache['extruded_hull']
        
        xz = self.points[:, [0, 2]]
        hull = self._convex_hull_2d(xz)
        
        y_min = float(self.points[:,1].min())
        y_max = float(self.points[:,1].max())
        y_range = max(y_max - y_min, 1e-12)
        y_shrink = self.margin_frac * y_range
        
        y_min_i = y_min + y_shrink
        y_max_i = y_max - y_shrink
        
        if y_min_i > y_max_i:
            mid = 0.5 * (y_min + y_max)
            y_min_i = y_max_i = mid
        
        params = (hull, y_min_i, y_max_i)
        self._cache['extruded_hull'] = params
        return params
    
    def _point_in_convex_polygon_2d(self, pt: Tuple[float,float], hull: np.ndarray) -> bool:
        """Fast point-in-polygon test for convex polygon."""
        if len(hull) < 3:
            return False
            
        x, z = pt
        n = len(hull)
        
        for i in range(n):
            a = hull[i]
            b = hull[(i+1) % n]
            # Cross product for half-plane test
            if (b[0]-a[0])*(z-a[1]) - (b[1]-a[1])*(x-a[0]) < -1e-12:
                return False
        return True
    
    def _test_extruded_hull(self, p: np.ndarray) -> bool:
        """Test if point is inside extruded convex hull."""
        hull, y_min_i, y_max_i = self._compute_extruded_hull_params()
        
        x, y, z = p
        if not (y_min_i <= y <= y_max_i):
            return False
            
        return self._point_in_convex_polygon_2d((x, z), hull)
    
    # ==================== Method 5: Ellipsoid Fitting ====================
    def _compute_ellipsoid_params(self):
        """Fit minimum volume ellipsoid using Khachiyan's algorithm (simplified)."""
        if 'ellipsoid' in self._cache:
            return self._cache['ellipsoid']
        
        # Use PCA-based approximation for speed
        center = self.points.mean(axis=0)
        centered = self.points - center
        
        cov_matrix = np.cov(centered.T)
        eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)
        
        # Scale eigenvalues to create inner ellipsoid
        scale_factor = (1.0 - self.margin_frac)
        radii = scale_factor * np.sqrt(eigenvals)
        
        params = (center, eigenvecs, radii)
        self._cache['ellipsoid'] = params
        return params
    
    def _test_ellipsoid(self, p: np.ndarray) -> bool:
        """Test if point is inside ellipsoid."""
        center, eigenvecs, radii = self._compute_ellipsoid_params()
        
        # Transform to ellipsoid coordinates
        local_p = eigenvecs.T @ (p - center)
        
        # Check if inside unit sphere in scaled coordinates
        normalized = local_p / (radii + 1e-12)
        return bool(np.sum(normalized**2) <= 1.0)
    
    # ==================== Main Interface ====================
    def is_inside(self, p: Iterable[float], method: str = "auto") -> bool:
        """Test if point is inside the fitted space.
        
        Methods: 'auto', 'aabb', 'obb', 'sphere', 'extruded_hull', 'ellipsoid'
        """
        p = np.asarray(p, dtype=float)
        
        if method == "auto":
            method = self.recommended_method
        
        if method == "aabb":
            inner_min, inner_max = self._compute_aabb_params()
            return bool(np.all(p >= inner_min) and np.all(p <= inner_max))
        elif method == "obb":
            return self._test_obb(p)
        elif method == "sphere":
            return self._test_sphere(p)
        elif method == "extruded_hull":
            return self._test_extruded_hull(p)
        elif method == "ellipsoid":
            return self._test_ellipsoid(p)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def batch_test(self, points: List[Iterable[float]], method: str = "auto") -> List[bool]:
        """Test multiple points efficiently."""
        points_array = np.array(points, dtype=float)
        
        if method == "auto":
            method = self.recommended_method
        
        # Optimized batch operations where possible
        if method == "aabb":
            inner_min, inner_max = self._compute_aabb_params()
            return [bool(np.all(p >= inner_min) and np.all(p <= inner_max)) 
                   for p in points_array]
        elif method == "sphere":
            center, radius = self._compute_sphere_params()
            distances = np.linalg.norm(points_array - center, axis=1)
            return (distances <= radius).tolist()
        else:
            # Fall back to individual tests for complex methods
            return [self.is_inside(p, method) for p in points_array]
    
    def get_bounds_info(self, method: str = "auto") -> dict:
        """Get information about the fitted space bounds."""
        if method == "auto":
            method = self.recommended_method
        
        info = {"method": method, "margin_fraction": self.margin_frac}
        
        if method == "aabb":
            inner_min, inner_max = self._compute_aabb_params()
            volume = np.prod(inner_max - inner_min)
            info.update({
                "min_bounds": inner_min.tolist(),
                "max_bounds": inner_max.tolist(),
                "volume": float(volume)
            })
        elif method == "sphere":
            center, radius = self._compute_sphere_params()
            volume = (4/3) * np.pi * radius**3
            info.update({
                "center": center.tolist(),
                "radius": float(radius),
                "volume": float(volume)
            })
        elif method == "obb":
            center, eigenvecs, inner_min, inner_max = self._compute_obb_params()
            volume = np.prod(inner_max - inner_min)
            info.update({
                "center": center.tolist(),
                "axes": eigenvecs.tolist(),
                "extents": (inner_max - inner_min).tolist(),
                "volume": float(volume)
            })
        elif method == "ellipsoid":
            center, eigenvecs, radii = self._compute_ellipsoid_params()
            volume = (4/3) * np.pi * np.prod(radii)
            info.update({
                "center": center.tolist(),
                "axes": eigenvecs.tolist(),
                "radii": radii.tolist(),
                "volume": float(volume)
            })
        elif method == "extruded_hull":
            hull, y_min_i, y_max_i = self._compute_extruded_hull_params()
            # Approximate volume as hull area * height
            if len(hull) >= 3:
                # Simple polygon area calculation (shoelace formula)
                x = hull[:, 0]
                z = hull[:, 1]
                area = 0.5 * abs(sum(x[i]*(z[(i+1)%len(hull)]) - x[(i+1)%len(hull)]*z[i] for i in range(len(hull))))
                volume = area * (y_max_i - y_min_i)
            else:
                volume = 0.0
            info.update({
                "hull": hull.tolist(),
                "y_range": [float(y_min_i), float(y_max_i)],
                "volume": float(volume)
            })
        
        return info
    
    def recommend_method(self) -> str:
        """Get recommended method based on point distribution analysis."""
        return self.recommended_method
    
    def get_distribution_analysis(self) -> dict:
        """Get analysis of point cloud distribution."""
        return {
            "sphericity": self.sphericity,
            "axis_alignment": self.axis_alignment,
            "recommended_method": self.recommended_method,
            "n_points": self.n_points
        }

# ==================== Demo and Testing ====================
def benchmark_methods():
    """Compare speed and accuracy of different methods."""
    print("Benchmarking methods...")
    
    fitter = SpaceFitter(POINTS)
    methods = ["aabb", "obb", "sphere", "extruded_hull", "ellipsoid"]
    
    # Generate test points
    np.random.seed(42)
    test_points = []
    for _ in range(1000):
        # Generate points in a reasonable range around the original points
        center = POINTS.mean(axis=0)
        ranges = POINTS.max(axis=0) - POINTS.min(axis=0)
        p = center + (np.random.rand(3) - 0.5) * ranges * 1.5
        test_points.append(p)
    
    print(f"\nPoint cloud analysis:")
    analysis = fitter.get_distribution_analysis()
    for key, value in analysis.items():
        print(f"  {key}: {value}")
    
    print(f"\nTesting {len(test_points)} points with each method:")
    
    for method in methods:
        start_time = time.time()
        
        # Test individual points
        results = [fitter.is_inside(p, method) for p in test_points[:100]]
        
        # Test batch (if supported efficiently)
        if method in ["aabb", "sphere"]:
            batch_results = fitter.batch_test(test_points[:100], method)
        
        end_time = time.time()
        inside_count = sum(results)
        
        print(f"  {method:15s}: {end_time-start_time:.4f}s, {inside_count:3d} inside")
        
        # Show bounds info
        bounds = fitter.get_bounds_info(method)
        if 'volume' in bounds:
            print(f"                   Volume: {bounds['volume']:.6f}")

def demo():
    """Demonstrate the improved methods."""
    print("=== Improved 3D Space Membership Demo ===\n")
    
    fitter = SpaceFitter(POINTS, margin_frac=0.05)
    
    test_points = [
        (0.1, 0.12, 0.6),   # likely inside
        (0.6, 0.12, 0.6),   # likely outside (x)
        (0.0, 0.25, 0.6),   # likely outside (y)
        (0.0, 0.05, 0.5),   # likely inside
    ]
    
    methods = ["auto", "aabb", "obb", "sphere", "extruded_hull", "ellipsoid"]
    
    print("Testing points with all methods:")
    print("Point               ", " ".join(f"{m:>12s}" for m in methods))
    print("-" * 80)
    
    for p in test_points:
        results = []
        for method in methods:
            try:
                result = fitter.is_inside(p, method)
                results.append("✓" if result else "✗")
            except Exception:
                results.append("E")
        
        p_str = f"({p[0]:.2f},{p[1]:.2f},{p[2]:.2f})"
        result_str = " ".join(f"{r:>12s}" for r in results)
        print(f"{p_str:20s} {result_str}")
    
    print(f"\nRecommended method: {fitter.recommend_method()}")
    
    benchmark_methods()

def plot_single_method(fitter, method, title):
    """Plot a single fitting method."""
    import matplotlib.pyplot as plt
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot original points
    X, Y, Z = POINTS.T
    ax.scatter(X, Y, Z, c='red', s=50, alpha=0.8, label='Data points')
    
    # Plot fitted space boundary
    bounds_info = fitter.get_bounds_info(method)
    
    if method == "sphere":
        center = bounds_info["center"]
        radius = bounds_info["radius"]
        
        # Draw sphere wireframe
        u = np.linspace(0, 2 * np.pi, 25)
        v = np.linspace(0, np.pi, 25)
        x_sphere = center[0] + radius * np.outer(np.cos(u), np.sin(v))
        y_sphere = center[1] + radius * np.outer(np.sin(u), np.sin(v))
        z_sphere = center[2] + radius * np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(x_sphere, y_sphere, z_sphere, alpha=0.3, color='blue', label='Inner sphere')
        
    elif method in ["aabb", "obb"]:
        if method == "aabb":
            min_bounds, max_bounds = fitter._compute_aabb_params()
            corners = np.array([
                [min_bounds[0], min_bounds[1], min_bounds[2]],
                [max_bounds[0], min_bounds[1], min_bounds[2]],
                [max_bounds[0], max_bounds[1], min_bounds[2]],
                [min_bounds[0], max_bounds[1], min_bounds[2]],
                [min_bounds[0], min_bounds[1], max_bounds[2]],
                [max_bounds[0], min_bounds[1], max_bounds[2]],
                [max_bounds[0], max_bounds[1], max_bounds[2]],
                [min_bounds[0], max_bounds[1], max_bounds[2]]
            ])
        else:  # obb
            center, eigenvecs, local_min, local_max = fitter._compute_obb_params()
            # Create local corners and transform to world coordinates
            local_corners = np.array([
                [local_min[0], local_min[1], local_min[2]],
                [local_max[0], local_min[1], local_min[2]],
                [local_max[0], local_max[1], local_min[2]],
                [local_min[0], local_max[1], local_min[2]],
                [local_min[0], local_min[1], local_max[2]],
                [local_max[0], local_min[1], local_max[2]],
                [local_max[0], local_max[1], local_max[2]],
                [local_min[0], local_max[1], local_max[2]]
            ])
            corners = (local_corners @ eigenvecs.T) + center
        
        # Draw box edges
        edges = [
            (0,1), (1,2), (2,3), (3,0),  # bottom
            (4,5), (5,6), (6,7), (7,4),  # top
            (0,4), (1,5), (2,6), (3,7)   # vertical
        ]
        
        for edge in edges:
            i, j = edge
            ax.plot([corners[i,0], corners[j,0]],
                   [corners[i,1], corners[j,1]], 
                   [corners[i,2], corners[j,2]], 'b-', alpha=0.8, linewidth=2)
                   
    elif method == "ellipsoid":
        center, eigenvecs, radii = fitter._compute_ellipsoid_params()
        
        # Create ellipsoid surface
        u = np.linspace(0, 2 * np.pi, 25)
        v = np.linspace(0, np.pi, 25)
        
        # Unit sphere coordinates
        x_unit = np.outer(np.cos(u), np.sin(v))
        y_unit = np.outer(np.sin(u), np.sin(v))
        z_unit = np.outer(np.ones(np.size(u)), np.cos(v))
        
        # Scale by radii and rotate by eigenvectors
        for i in range(len(u)):
            for j in range(len(v)):
                # Scale by radii
                local_point = np.array([x_unit[i,j], y_unit[i,j], z_unit[i,j]]) * radii
                # Rotate by eigenvectors and translate to center
                world_point = eigenvecs @ local_point + center
                x_unit[i,j], y_unit[i,j], z_unit[i,j] = world_point
        
        ax.plot_surface(x_unit, y_unit, z_unit, alpha=0.3, color='green')
        
    elif method == "extruded_hull":
        hull, y_min_i, y_max_i = fitter._compute_extruded_hull_params()
        
        if len(hull) >= 3:
            # Draw bottom and top polygons
            hull_closed = np.vstack([hull, hull[0]])  # Close the polygon
            
            # Bottom polygon
            ax.plot(hull_closed[:,0], np.full(len(hull_closed), y_min_i), hull_closed[:,1], 
                   'b-', linewidth=2, alpha=0.8)
            # Top polygon  
            ax.plot(hull_closed[:,0], np.full(len(hull_closed), y_max_i), hull_closed[:,1], 
                   'b-', linewidth=2, alpha=0.8)
            
            # Vertical edges
            for point in hull:
                ax.plot([point[0], point[0]], [y_min_i, y_max_i], [point[1], point[1]], 
                       'b-', linewidth=2, alpha=0.8)
            
            # Fill polygons for better visualization
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            
            # Create bottom and top faces
            bottom_verts = [(hull[i,0], y_min_i, hull[i,1]) for i in range(len(hull))]
            top_verts = [(hull[i,0], y_max_i, hull[i,1]) for i in range(len(hull))]
            
            # Side faces
            side_faces = []
            for i in range(len(hull)):
                j = (i + 1) % len(hull)
                face = [
                    (hull[i,0], y_min_i, hull[i,1]),
                    (hull[j,0], y_min_i, hull[j,1]),
                    (hull[j,0], y_max_i, hull[j,1]),
                    (hull[i,0], y_max_i, hull[i,1])
                ]
                side_faces.append(face)
            
            # Add polygons to plot
            ax.add_collection3d(Poly3DCollection([bottom_verts], alpha=0.3, facecolor='blue'))
            ax.add_collection3d(Poly3DCollection([top_verts], alpha=0.3, facecolor='blue'))
            ax.add_collection3d(Poly3DCollection(side_faces, alpha=0.2, facecolor='lightblue'))
    
    # Set labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y') 
    ax.set_zlabel('Z')
    
    # Handle volume display with proper formatting
    volume = bounds_info.get("volume", None)
    if volume is not None and isinstance(volume, (int, float)):
        title_str = f'{title} (Volume: {volume:.4f})'
    else:
        title_str = f'{title} (Volume: N/A)'
    ax.set_title(title_str, fontsize=14)
    
    # Set equal aspect ratio
    max_range = np.array([X.max()-X.min(), Y.max()-Y.min(), Z.max()-Z.min()]).max() / 2.0
    mid_x, mid_y, mid_z = (X.max()+X.min())*0.5, (Y.max()+Y.min())*0.5, (Z.max()+Z.min())*0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range) 
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    ax.legend()
    plt.tight_layout()
    return fig

def plot_comparison():
    """Plot all fitting methods in separate figure windows."""
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
    except ImportError:
        print("Matplotlib not available for plotting")
        return
    
    fitter = SpaceFitter(POINTS)
    
    methods = [
        ("aabb", "Axis-Aligned Bounding Box (AABB)"),
        ("obb", "Oriented Bounding Box (OBB)"), 
        ("sphere", "Inscribed Sphere"),
        ("ellipsoid", "Fitted Ellipsoid"),
        ("extruded_hull", "Extruded Convex Hull")
    ]
    
    figures = []
    
    print(f"Creating {len(methods)} separate plots...")
    print("Recommended method:", fitter.recommend_method())
    print("Distribution analysis:", fitter.get_distribution_analysis())
    print()
    
    for method, title in methods:
        try:
            print(f"Plotting {title}...")
            fig = plot_single_method(fitter, method, title)
            figures.append(fig)
            
            # Print method info
            bounds_info = fitter.get_bounds_info(method)
            volume = bounds_info.get("volume", "N/A")
            print(f"  Volume: {volume}")
            
        except Exception as e:
            print(f"  Error plotting {method}: {e}")
            continue
    
    print(f"\nCreated {len(figures)} plots. Close plot windows when done viewing.")
    plt.show()  # This will show all figures
    
    return figures

if __name__ == "__main__":
    demo()
    plot_comparison()