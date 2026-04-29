import numpy as np
from scipy.spatial import KDTree
import open3d as o3d

# Intrinsics scaled for 1080p
intrinsics = {
    'fx': 806.68, 'fy': 806.68,
    'cx': 420.92, 'cy': 972.95
}

class DepthMapRegistrator:
    """
    Maintains a rolling angular-binned point cloud map that is warped forward each frame using the estimated camera motion,
    ages out stale points after max_age_frames, and deduplicates by angular bin, keeping the youngest observation per bin

    Supports single-sensor (LiDAR or stereo) and smart-fusion
    """

    def __init__(self, camera_intrinsics, max_age_frames=10, angular_res_deg=0.5):
        self.fx = camera_intrinsics['fx']
        self.fy = camera_intrinsics['fy']
        self.cx = camera_intrinsics['cx']
        self.cy = camera_intrinsics['cy']
        
        # Geometric Parameters
        self.max_pixel_dist = 20.0
        self.max_3d_distance = 0.05 
        self.max_depth_limit = 40.0

        self.max_age = max_age_frames
        self.angular_res = np.radians(angular_res_deg)

        # persistent maps for each sensor
        self.map_points_lidar = np.empty((0, 3))
        self.map_ages_lidar = np.empty((0,))
        self.map_points_stereo = np.empty((0, 3))
        self.map_ages_stereo = np.empty((0,))

    # Geometry helper functions
    def pixel_to_normalized_ray(self, u, v):
        """Unproject a pixel (u, v) to a unit-Z normalized ray."""
        x = (u - self.cx) / self.fx
        y = (v - self.cy) / self.fy
        return np.array([x, y, 1.0])

    def cartesian_to_spherical_angles(self, points_3d):
        """Convert Nx3 Cartesian points to (azimuth, polar) angle pairs."""
        points_3d = np.atleast_2d(points_3d)
        x = points_3d[:, 0]
        y = points_3d[:, 1]
        z = points_3d[:, 2]
        r = np.linalg.norm(points_3d, axis=1)
        r[r == 0] = 1e-6
        azimuth = np.arctan2(x, z)
        polar = np.arcsin(np.clip(y / r, -1.0, 1.0))
        return np.column_stack((azimuth, polar))

    def _build_2d_tree(self, map_points):
        """Projects 3D points to 2D pixels and builds a KDTree"""
        if len(map_points) < 4:
            return None
        
        X = map_points[:, 0]
        Y = map_points[:, 1]
        Z = map_points[:, 2]
        
        u_proj = (self.fx * X / Z) + self.cx
        v_proj = (self.fy * Y / Z) + self.cy
        pc_pixels = np.column_stack((u_proj, v_proj))
        
        return KDTree(pc_pixels)

    # Persistent map update
    def update_map(self, map_points, map_ages, new_cloud, T_motion=None):
        # Warp existing map
        if len(map_points) > 0 and T_motion is not None:
            N = len(map_points)
            pc_homo    = np.hstack((map_points, np.ones((N, 1))))
            map_points = (T_motion @ pc_homo.T).T[:, :3]

        # Age and prune points
        if len(map_ages) > 0:
            map_ages = map_ages + 1         
        if len(map_points) > 0:
            valid      = (map_points[:, 2] > 0.1) & (map_points[:, 2] < self.max_depth_limit) & (map_ages <= self.max_age)
            map_points = map_points[valid]
            map_ages   = map_ages[valid]

        # Merge new observations
        if new_cloud is not None and len(new_cloud) > 0:
            new_valid = new_cloud[(new_cloud[:, 2] > 0.1) & (new_cloud[:, 2] < self.max_depth_limit)]
            if len(new_valid) > 0:
                if len(map_points) > 0:
                    map_points = np.vstack((map_points, new_valid))
                    map_ages   = np.concatenate((map_ages, np.zeros(len(new_valid))))
                else:
                    map_points = new_valid
                    map_ages   = np.zeros(len(new_valid))

        # Bin deduplication
        if len(map_points) > 0:
            angles       = self.cartesian_to_spherical_angles(map_points)
            az_bins      = np.round(angles[:, 0] / self.angular_res).astype(int)
            pol_bins     = np.round(angles[:, 1] / self.angular_res).astype(int)
            stacked_bins = np.column_stack((az_bins, pol_bins))

            sort_idx            = np.argsort(map_ages)       # youngest first
            stacked_sorted      = stacked_bins[sort_idx]
            _, unique_idx       = np.unique(stacked_sorted, axis=0, return_index=True)
            final_idx           = sort_idx[unique_idx]

            map_points = map_points[final_idx]
            map_ages   = map_ages[final_idx]

        return map_points, map_ages

    # Depth query
    def estimate_depth_for_feature(self, u, v, ray, tree, pc_filtered):
        distances, indices = tree.query([u, v], k=10)
        
        # Filter by maximum distance
        valid_mask = distances < self.max_pixel_dist
        if np.sum(valid_mask) < 4:
            return None
            
        valid_indices = indices[valid_mask]
        local_points = pc_filtered[valid_indices]
        local_Z = local_points[:, 2]
        
        Z_candidate = None
        
        # Depth Edge Detection
        if np.max(local_Z) - np.min(local_Z) > 1.0:
            Z_candidate = np.min(local_Z)
        else:
            # SVD Plane Fitting
            centroid = np.mean(local_points, axis=0)
            centered = local_points - centroid
            U, S, Vt = np.linalg.svd(centered)
            
            if S[1] < 1e-4:
                Z_candidate = local_Z[0]
            else:
                normal = Vt[2, :]
                if normal[2] > 0:
                    normal = -normal
                    
                ray_dot_n = np.dot(ray, normal)
                if abs(ray_dot_n) < 1e-6:
                    return None
                    
                Z_intersect = np.dot(centroid, normal) / ray_dot_n
                
                # Sanity check bounds
                if Z_intersect <= 0 or Z_intersect > self.max_depth_limit or abs(Z_intersect - centroid[2]) > 1.0:
                    Z_candidate = centroid[2]
                else:
                    Z_candidate = Z_intersect

        # Absolute 3D distance check
        if Z_candidate is not None:
            proposed_3d_point = ray * Z_candidate
            distances_3d = np.linalg.norm(local_points - proposed_3d_point, axis=1)
            
            if np.min(distances_3d) > self.max_3d_distance:
                return None
            return Z_candidate
            
        return None

    def associate_depth(self, features_2d, point_cloud, T_motion=None):
        self.map_points_lidar, self.map_ages_lidar = self.update_map(
            self.map_points_lidar, self.map_ages_lidar, point_cloud, T_motion
        )

        tree = self._build_2d_tree(self.map_points_lidar)

        depths = []
        for feature in features_2d:
            u, v = feature.ravel()
            ray  = self.pixel_to_normalized_ray(u, v)
            
            if tree is None:
                depths.append(None)
            else:
                depths.append(self.estimate_depth_for_feature(u, v, ray, tree, self.map_points_lidar))

        return np.array(depths, dtype=object)

    def associate_depth_smart_fusion(self, features_2d, pc_lidar, pc_stereo, T_motion_lidar=None, T_motion_stereo=None):
        self.map_points_lidar, self.map_ages_lidar = self.update_map(
            self.map_points_lidar, self.map_ages_lidar, pc_lidar, T_motion_lidar
        )
        self.map_points_stereo, self.map_ages_stereo = self.update_map(
            self.map_points_stereo, self.map_ages_stereo, pc_stereo, T_motion_stereo
        )

        tree_lidar = self._build_2d_tree(self.map_points_lidar)
        tree_stereo = self._build_2d_tree(self.map_points_stereo)

        depths, sources = [], []
        for feature in features_2d:
            u, v = feature.ravel()
            ray  = self.pixel_to_normalized_ray(u, v)

            Z, source = None, None

            if tree_lidar is not None:
                Z = self._estimate_depth_for_feature(u, v, ray, tree_lidar, self.map_points_lidar)
                if Z is not None:
                    source = 'lidar'

            if Z is None and tree_stereo is not None:
                Z = self._estimate_depth_for_feature(u, v, ray, tree_stereo, self.map_points_stereo)
                if Z is not None:
                    source = 'stereo'

            depths.append(Z)
            sources.append(source)

        return np.array(depths, dtype=object), sources

    def associate_depth_naive_fusion(self, features_2d, pc_lidar, pc_stereo, T_motion=None):
        clouds = [c for c in [pc_lidar, pc_stereo] if c is not None and len(c) > 0]
        combined = np.vstack(clouds) if clouds else None
        return self.associate_depth(features_2d, combined, T_motion)

    def reset(self):
        self.map_points_lidar = np.empty((0, 3))
        self.map_ages_lidar = np.empty((0,))
        self.map_points_stereo = np.empty((0, 3))
        self.map_ages_stereo = np.empty((0,))

def load_ply_point_cloud(ply_path, extrinsic_matrix=None):
    pcd = o3d.io.read_point_cloud(ply_path)
    if len(pcd.points) > 0 and extrinsic_matrix is not None:
        pcd.transform(extrinsic_matrix)
    return np.asarray(pcd.points)
