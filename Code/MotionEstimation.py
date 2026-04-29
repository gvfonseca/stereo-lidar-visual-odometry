import numpy as np
from scipy.optimize import least_squares

def skew_symmetric(theta):
    """
    Gives the skew symmetric theta hat for a given theta.
    """
    theta = theta.ravel()
    return np.array([
        [ 0.0, -theta[2], theta[1]],
        [ theta[2], 0.0, -theta[0]],
        [-theta[1], theta[0], 0.0 ],
    ])

def rodrigues_formula(theta):
    """
    Implementation of equation 7 for conversion of theta vector into rotation matrix R through exponential map.
    """
    theta = theta.ravel()
    rotation_angle = np.linalg.norm(theta) # Denominator of normalization (actual rotation value) 
    theta_hat = skew_symmetric(theta)

    # Follow paper convention of performing second order taylor expansion if angle is too small
    if rotation_angle < 1e-8:
        return np.eye(3) + theta_hat + 0.5*theta_hat @ theta_hat
    
    # First line of equation 7 (i.e. angle is not small)
    normalized_theta_hat = theta_hat / rotation_angle
    eq_7 = np.eye(3) + normalized_theta_hat*np.sin(rotation_angle) + normalized_theta_hat @ normalized_theta_hat*(1.0 - np.cos(rotation_angle))
    return eq_7

def bisquare_weights(residuals, c = 4.685):
    """
    Calcuate a bisquare weight for each residual (based on Tukey's biweight so not sure if that is the same convention as the paper).
    Guards against outliers.
    https://www.itl.nist.gov/div898/handbook/mpc/section6/mpc6522.htm
    """
    median_absolute_deviation = np.median(np.abs(residuals - np.median(residuals)))
    sigma = median_absolute_deviation / 0.6745
    if sigma < 1e-12:
        return np.ones(len(residuals))
    u = residuals / (c * sigma)
    return np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0)

def stack_features(motion_vector, features_depth, features_no_depth):
    """
    Stack the feature equations based if they are contributing depth present equations or depth absent equations.
    """
    T = motion_vector[:3].ravel()
    R = rodrigues_formula(motion_vector[3:6]) 
    
    x_bar_k_d, x_prev_3d = features_depth
    x_bar_k_nd, x_bar_prev_nd = features_no_depth
    
    stacked_eq = []
    
    # Vectorize features with depth (contributing two equations for depth case)
    if len(x_bar_k_d) > 0:
        x_bar = x_bar_k_d[:, 0]
        y_bar = x_bar_k_d[:, 1]
        
        term3 = R[0] - x_bar[:, np.newaxis] * R[2]
        eq_3 = np.sum(term3 * x_prev_3d, axis=1) + T[0] - x_bar * T[2]
        
        term4 = R[1] - y_bar[:, np.newaxis] * R[2]
        eq_4 = np.sum(term4 * x_prev_3d, axis=1) + T[1] - y_bar * T[2]
        
        depth_res = np.empty((2 * len(x_bar_k_d),))
        depth_res[0::2] = eq_3
        depth_res[1::2] = eq_4
        stacked_eq.append(depth_res)
        
    # Vectorize Features without Depth
    if len(x_bar_k_nd) > 0:
        x_bar = x_bar_k_nd[:, 0]
        y_bar = x_bar_k_nd[:, 1]
        
        v1 = -y_bar * T[2] + T[1]
        v2 = x_bar * T[2] - T[0]
        v3 = -x_bar * T[1] + y_bar * T[0]
        v_matrix = np.column_stack((v1, v2, v3)) 
        
        x_prev_homo = np.column_stack((x_bar_prev_nd, np.ones(len(x_bar_prev_nd)))) 
        
        Rx_prev = x_prev_homo @ R.T 
        eq_6 = np.sum(v_matrix * Rx_prev, axis=1)
        
        stacked_eq.append(eq_6)
        
    if len(stacked_eq) > 0:
        return np.concatenate(stacked_eq)
    else:
        return np.array([])

class MotionEstimator:
    def __init__(self, intrinsics, max_iterations=50, inlier_ratio_threshold=0.5, convergence_tolerance: float = 1e-8):
        self.fx = intrinsics['fx']
        self.fy = intrinsics['fy']
        self.cx = intrinsics['cx']
        self.cy = intrinsics['cy']

        # Algorithm 1 in paper has a couple somewhat nebulous constants that for now just have shot in the dark defaults
        # TODO: Tuning imperfect
        self.max_iterations = max_iterations
        self.inlier_ratio_threshold = inlier_ratio_threshold
        self.convergence_tolerance = convergence_tolerance

        # Algorithm 1 suggests constant velocity model with zero for first frame
        # prev_theta is previous rotation and prev_t is previous translation
        self.prev_t = np.zeros((3, 1))
        self.prev_theta = np.zeros(3)

    def normalize(self, pixel_coordinates):
        """
        Normalize pixel coordinates such that the depth information (unknown) is 1 (implicit not carried around).
        Assumes that parameters are in 2D pixels (uses camera intrinsics to get into camera reference frame C).
        """
        return np.array([(pixel_coordinates[0] - self.cx) / self.fx, (pixel_coordinates[1] - self.cy) / self.fy])

    def project_to_camera(self, pixel_coordinates, depth):
        """
        Takes pixel with known depth and converts it to camera reference frame C (using depth information as z).
        """
        x_bar, y_bar = self.normalize(pixel_coordinates)
        return np.array([x_bar * depth, y_bar * depth, depth])

    # Added vectorization for filter
    def filter_features_by_depth(self, prev_pts, curr_pts, prev_depths):
        """
        Sort each tracked feature pair into one of two lists based on if it has a depth associated or not (no matter the source of the depth information).
        """
        depth_k = []
        depth_prev3d = []
        nodepth_k = []
        nodepth_prev = []

        for point in range(len(prev_pts)):
            pixel_coords_prev = np.array(prev_pts[point]).ravel()[:2]
            pixel_coords_curr = np.array(curr_pts[point]).ravel()[:2]

            # Get coordinates in the camera frame (normalized such that z coordinate is 1 based on notation from paper,
            # i.e. depth not known for current frame but may be known for previous frame)
            x_bar_k = self.normalize(pixel_coords_curr)
            depth = prev_depths[point]

            if depth is not None:
                # Depth was associated with this point previously
                try:
                    Z = float(depth)
                    if Z > 0.1:  
                        x_prev = self.project_to_camera(pixel_coords_prev, Z)
                        depth_k.append(x_bar_k)
                        depth_prev3d.append(x_prev)
                        continue
                except (TypeError, ValueError):
                    pass

            # Depth was not associated with previous point
            # TODO: Again this may be where a check needs to come in to see if this feature has been tracked for a couple
            # frames (then can get additional depth information this way). May make sense here or in the depth map registration
            x_bar_prev = self.normalize(pixel_coords_prev)
            nodepth_k.append(x_bar_k)
            nodepth_prev.append(x_bar_prev)

        features_depth = (np.array(depth_k), np.array(depth_prev3d))
        features_no_depth = (np.array(nodepth_k), np.array(nodepth_prev))
        
        return features_depth, features_no_depth

    def estimate_motion(self, prev_pts, curr_pts, prev_depths):
        features_depth, features_no_depth = self.filter_features_by_depth(prev_pts, curr_pts, prev_depths)
        num_d = len(features_depth[0])
        num_nd = len(features_no_depth[0])
        n_feature_equations = (2 * num_d) + num_nd 

        # Levenberg-Marquardt requires at least 6 equations to solve for 6 variables
        if n_feature_equations < 6:
             print(f"Not enough features returning previous motion")
             # Fall back to the constant velocity model (carry over previous motion)
             return rodrigues_formula(self.prev_theta).T, -rodrigues_formula(self.prev_theta).T @ self.prev_t

        weights = np.ones(n_feature_equations) 

        motion_vector = np.concatenate([self.prev_t.ravel(), self.prev_theta])
        prev_motion_vector = motion_vector.copy()

        # Main outer loop for optimization (Levenberg-Marquardt implemented in least_squares wrapper)
        for iter in range(self.max_iterations):
            weights = bisquare_weights(stack_features(motion_vector, features_depth, features_no_depth)) # Calculate new bisquare weight for each feature based on residuals
            sqrt_weights = np.sqrt(np.maximum(weights, 0.0))
            result = least_squares(
                lambda motion_vector: sqrt_weights * stack_features(motion_vector, features_depth, features_no_depth),
                motion_vector, method='lm', max_nfev=20,
                ftol=1e-14, xtol=self.convergence_tolerance, gtol=1e-14,
            )
            motion_vector = result.x # Update motion vector (step towards minimization from Levenberg-Marquardt)

            # Run the inlier ratio check and skip frame if failed 
            if np.mean(weights > 0.0) < self.inlier_ratio_threshold:
                print("Frame skip")
                return rodrigues_formula(self.prev_theta).T, -rodrigues_formula(self.prev_theta).T @ self.prev_t

            # Run the convergence check
            if np.linalg.norm(motion_vector - prev_motion_vector) < self.convergence_tolerance:
                break
            prev_motion_vector = motion_vector.copy()

        # Unpack final solution and store for next frame initialization
        self.prev_t = motion_vector[0:3].reshape(3, 1)
        self.prev_theta = motion_vector[3:6]
        R = rodrigues_formula(self.prev_theta) # This returned the rotation matrix previously so just keeping that convention

        # Fix for Z motion being flipped
        R_camera = R.T 
        t_camera = -R.T @ self.prev_t

        return R_camera, t_camera