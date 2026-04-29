import numpy as np
from scipy.optimize import least_squares
from collections import defaultdict
from MotionEstimation import rodrigues_formula

SIGMA_LIDAR_M = 0.02 # Standard deviation of lidar (known pretty reliable)
CONSTANT_STEREO = 0.01 # TODO: Proportionality constant (no idea what this should be since the paper just says proportional to squared depth for stereo)

class OmegaMatrix:
    def __init__(self, fx, depth, source):
        """
        Weightings for the three diagonal entries in omega (matrix constructed per feature so each has individual source)
        Lidar uses the known uncertainty and stereo uses depth (but see above for tuning)
        """
        self.w_xy = 1/fx

        if source == 'lidar':
            self.w_z = 1.0 / SIGMA_LIDAR_M
        elif source == 'stereo':
            self.w_z = 1.0 / (CONSTANT_STEREO * max(float(depth), 0.1)**2)
        else:
            # Unknown source so treat as unknown depth (conservative)
            self.w_z = 0.0

    def apply(self, e_x, e_y, e_z):
        return np.stack([e_x * self.w_xy,
                         e_y * self.w_xy,
                         e_z * self.w_z], axis=1)

def R_to_vec(R):
    """
    Rotation matrix to Rodrigues rotation vector
    """
    cos_a = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos_a)
    if angle < 1e-8:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2],
                     R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]]) / (2.0 * np.sin(angle))
    return angle * axis

def abs_poses_from_keyframes(keyframes: list):
    """
    Build initial absolute scene-frame poses from stored inter-KF transforms
    Used only to initialize the optimisation vector and landmark positions
    """
    abs_R = [np.eye(3)]
    abs_t = [np.zeros(3)]
    for kf in keyframes[1:]:
        R_k = np.asarray(kf['R'])
        t_k = np.asarray(kf['t']).ravel()
        abs_R.append(R_k @ abs_R[-1])
        abs_t.append(R_k @ abs_t[-1] + t_k)
    return abs_R, abs_t

class BundleAdjuster:
    def __init__(self, intrinsics: dict):
        self.fx = float(intrinsics['fx'])
        self.fy = float(intrinsics['fy'])
        self.cx = float(intrinsics['cx'])
        self.cy = float(intrinsics['cy'])

        # Paper says to take one image out of every five with 8 accumulated keyframes
        self.keyframe_count = 8
        self.keyframe_interval = 5 

        # TODO: The paper says F2F poses provide only an "initial guess" to BA meaning the prior should be small relative to the feature terms (but still not really sure what the scale is here)
        self.w_pose = 1.0

        self.keyframes = []
        self.frame_count = 0
        self.accum_R = np.eye(3)
        self.accum_t = np.zeros(3)

    def add_frame(self, R_scene: np.ndarray, t_scene: np.ndarray, feature_ids, features_px, depths, depth_sources=None):
        """
        Called every camera frame in main with the frame-to-frame motion estimation (and once enough frames are accumulated the refined motion is returned for that interval)
        """
        self.frame_count += 1
        R_scene = np.asarray(R_scene)
        t_scene = np.asarray(t_scene).ravel()

        # Accumulate the motion between keyframes so the original total transformations between each keyframe is created (this is the transformation being optimized)
        self.accum_R = R_scene @ self.accum_R
        self.accum_t = R_scene @ self.accum_t + t_scene

        if self.frame_count % self.keyframe_interval != 0:
            return None

        # Store keyframe observations (including depth and source)
        features_px = np.asarray(features_px)
        feature_info = {}
        for i, fid in enumerate(feature_ids):
            px = features_px[i].ravel()[:2]
            x_bar = (px[0] - self.cx) / self.fx
            y_bar = (px[1] - self.cy) / self.fy
            depth = depths[i]
            source = (depth_sources[i] if depth_sources is not None else ('lidar' if depth is not None else None))
            feature_info[int(fid)] = (x_bar, y_bar, depth, source)

        kf_R = np.eye(3) if len(self.keyframes) == 0 else self.accum_R.copy()
        kf_t = np.zeros(3) if len(self.keyframes) == 0 else self.accum_t.copy()
        self.keyframes.append({'R': kf_R, 't': kf_t, 'features': feature_info})

        self.accum_R = np.eye(3)
        self.accum_t = np.zeros(3)

        # If enough keyframes are accumulated then perform the bundle adjustment and clear the current window (this became refined motion)
        # Otherwise just return none to signal nothing should be done
        if len(self.keyframes) >= self.keyframe_count:
            result = self.bundle_adjust()
            self.clear()
            return result
        return None

    def clear(self):
        self.keyframes = []
        self.accum_R = np.eye(3)
        self.accum_t = np.zeros(3)
        self.frame_count = 0

    def bundle_adjust(self):
        """
        Minimise Eq. 11 over the current keyframe window
        This follows a bit of a different convention than Eq. 11 in that least squares is used with Leveburg-Marquadt instead of iSAM (primarily for visualization purposes and docker container schenanigans and windows support)
        NOTE: The weighting for the depth residual made most bundle adjustment attempts significantly worse, so for our purposes (and to avoid the incredibly frustrating tuning process without a great reference) the depth residual is removed from the final minimization 
        Currently BA only helps smooth over feature changing between frames but does not attempt to reconcile depths (again divergence but was the best result we found)
        """

        # Build multi-frame feature tracks
        track_data = defaultdict(dict)
        for j, kf in enumerate(self.keyframes):
            for fid, obs in kf['features'].items():
                track_data[fid][j] = obs

        # Only useful to look at features that show up in multiple frames (otherwise just discard them)
        valid = {fid: obs for fid, obs in track_data.items() if len(obs) >= 2}
        landmark_ids = sorted(valid.keys())

        if len(landmark_ids) < 10:
            print("Fewer than 10 multi-frame landmarks (skipping frame)")
            return None

        # Select most-observed landmarks up to maximum landmarks (just to make the optimization bearable)
        MAX_LM = 100
        if len(landmark_ids) > MAX_LM:
            landmark_ids = sorted(landmark_ids, key=lambda f: len(valid[f]), reverse=True)[:MAX_LM]
        nlm = len(landmark_ids)
        lm_map = {fid: i for i, fid in enumerate(landmark_ids)}

        # Initial absolute poses
        abs_R_init, abs_t_init = abs_poses_from_keyframes(self.keyframes)

        # Landmark initialisation (anchor frame depths only)
        # This is the tilde form (new representation in section 6) with normalized x and y now with depth
        # The depths are only used to initialize the landmark positions (which is a different convention from the paper but I was having a monstrous issue trying to get it to work)
        lm_init = np.zeros((nlm, 3))
        for fid in landmark_ids:
            li  = lm_map[fid]
            obs = valid[fid]
            placed = False
            for j in sorted(obs.keys()):
                x_bar, y_bar, depth, source = obs[j]
                if depth is not None and float(depth) > 0.1:
                    Z   = float(depth)
                    X_j = np.array([x_bar * Z, y_bar * Z, Z])
                    X_a = abs_R_init[j].T @ (X_j - abs_t_init[j])
                    if X_a[2] < 0.1:
                        continue
                    lm_init[li] = [X_a[0] / X_a[2], X_a[1] / X_a[2], X_a[2]]
                    placed = True
                    break
            if not placed:
                x_bar, y_bar, _, _ = next(iter(obs.values()))
                lm_init[li] = [x_bar, y_bar, 5.0] # TODO: Paper says just assume a default value if depth is not known (so 5.0m? I guess)

        # Pack initial optimisation vector
        poses_init = []
        for j in range(1, self.keyframe_count):
            poses_init.extend(abs_t_init[j])
            poses_init.extend(R_to_vec(abs_R_init[j]))
        poses_init = np.array(poses_init)
        num_pose_params = (self.keyframe_count - 1) * 6
        x0 = np.concatenate([poses_init, lm_init.ravel()])

        # Build vectorised observation arrays
        obs_list = []
        for fid in landmark_ids:
            li = lm_map[fid]
            for j, (x_bar, y_bar, depth, source) in valid[fid].items():
                if j == 0:
                    continue
                obs_list.append((j - 1, li, x_bar, y_bar)) # TODO: Depth not currently included

        if not obs_list:
            return None

        kf_idx_arr = np.array([o[0] for o in obs_list], dtype=int)
        lm_idx_arr = np.array([o[1] for o in obs_list], dtype=int)
        x_obs_arr = np.array([o[2] for o in obs_list])
        y_obs_arr = np.array([o[3] for o in obs_list])

        # Build Omega matrix weights from the paper
        # TODO: Omega matrix is rolled over from the faithful implementation trying to use depth priors (but this proved really unreliable so just setting the top most diagonal entries for x and y instead of depth)
        # Active point of investigation but this configuration is the best found (any time depth residuals are including even with really laborous tuning of omega this still outperforms it)
        w_xy_arr = np.full(len(obs_list), 1/self.fx) # Assuming 1 pixel error per fx

        def residuals(x: np.ndarray) -> np.ndarray:
            poses_x = x[:num_pose_params]
            lm_x = x[num_pose_params:].reshape(nlm, 3)

            # Decode independent absolute poses (no chaining unlike main and frame to frame)
            # Need to work on the optimization vector (that's why need to use base index)
            abs_Rs = np.empty((self.keyframe_count - 1, 3, 3))
            abs_ts = np.empty((self.keyframe_count - 1, 3))
            for k in range(self.keyframe_count - 1):
                base = k * 6
                abs_ts[k] = poses_x[base:base + 3]
                abs_Rs[k] = rodrigues_formula(poses_x[base + 3:base + 6])

            R_obs = abs_Rs[kf_idx_arr]
            t_obs = abs_ts[kf_idx_arr]

            # Get the coordinates of the landmark
            xbl = lm_x[lm_idx_arr, 0]
            ybl = lm_x[lm_idx_arr, 1]
            zl = lm_x[lm_idx_arr, 2]
            X_anchor = np.stack([xbl * zl, ybl * zl, zl], axis=1)

            # Forward projection (applying transformation to bring feature from anchor frame to frame of interest)
            X_cam = np.einsum('nij,nj->ni', R_obs, X_anchor) + t_obs

            Z = X_cam[:, 2]
            bad = Z < 1e-3
            Zs = np.where(bad, 1e-3, Z)

            xp = X_cam[:, 0] / Zs
            yp = X_cam[:, 1] / Zs

            # Residuals weighted by sqrt omega matrix according to Eq. 11 (NOTE: Omega matrix not currently being applied directly since ignoring depth term)
            e_x = xp - x_obs_arr
            e_y = yp - y_obs_arr
            e_z = 0 # TODO: Depth residual deliberately zeroed out to better reliability (including depths is passable just worse than F2F and without)

            r_x = e_x * w_xy_arr
            r_y = e_y * w_xy_arr

            # TODO: Depth residual deliberately zeroed out to better reliability (including depths is passable just worse than F2F and without)
            # Many hours have been wasted trying to track this down but the result is just simply better only using the depths as initialization
            e_z = 0 
            r_z = e_z * np.zeros(len(obs_list)) 

            res_feat = np.stack([r_x, r_y, r_z], axis=1)
            res_feat[bad] = 0.0 # Don't use landmarks behind the camera (found that this just likes to straighten out rotations and long turns)

            # Pose prior is "small and negligible" apparently (see above)
            res_prior = (poses_x - poses_init) * self.w_pose

            return np.concatenate([res_feat.ravel(), res_prior])

        # Just try Levenberg-Marquardt again like with frame to frame (iSAM2 doesn't have support for windows and docker container limits visualization debugging)
        try:
            result = least_squares(
                residuals, x0,
                method='lm',
                max_nfev=2000,
                ftol=1e-6, xtol=1e-6, gtol=1e-6,
            )
        except Exception as exc:
            print(f"Bundle adjustment failed: {exc}")
            return None

        poses_refined = result.x[:num_pose_params]

        # Decode refined absolute poses and return
        abs_poses_out = []
        for k in range(self.keyframe_count - 1):
            b = k * 6
            R_k = rodrigues_formula(poses_refined[b + 3:b + 6])
            t_k = poses_refined[b:b + 3]
            abs_poses_out.append((R_k, t_k))

        return abs_poses_out