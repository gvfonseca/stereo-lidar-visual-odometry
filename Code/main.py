import numpy as np
import cv2
import os
import glob
import argparse
import csv
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from FeatureTracking import DemoFeatureTracker
from MotionEstimation import MotionEstimator, rodrigues_formula
from BundleAdjustment import BundleAdjuster
from DepthMapRegistration import DepthMapRegistrator, load_ply_point_cloud, intrinsics

CONFIDENCE_LIDAR  = 1.0
CONFIDENCE_STEREO = 0.7

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visual Odometry Pipeline")
    parser.add_argument('--manual', action='store_true',
                        help="Step through frames manually with Spacebar")
    parser.add_argument('--sensor', type=str,
                        choices=['lidar', 'stereo', 'fusion_naive', 'fusion_smart'],
                        default='lidar')
    parser.add_argument('--vis',   action='store_true',
                        help="Show OpenCV visualization window")
    parser.add_argument('--frame', type=int, default=None,
                        help="Stop after this many frames")
    args = parser.parse_args()

    # Paths and sensor config
    video_path_l = "/home/wiselab/XR_Pipeline/offline_captures/capture_17/videos/left_rectified_conference.mp4"
    video_path_r = "/home/wiselab/XR_Pipeline/offline_captures/capture_17/videos/right_rectified_conference.mp4"
    video_fps    = 30.0

    cap = cv2.VideoCapture(video_path_l)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video resolution: {w}x{h}")
    cap.release()

    pc_files     = []
    stereo_files = []

    if args.sensor == 'lidar':
        print("LiDAR Mode (persistent map)")
        pc_folder = "/home/wiselab/XR_Pipeline/offline_captures/capture_17/lidar/pointclouds"
        pc_files = sorted(glob.glob(os.path.join(pc_folder, "*.ply")))
        pc_fps = 10.0
        extrinsic_file = os.path.join("calibration", "extrinsic_lidar_leftBM.txt")
        extrinsic_matrix = np.loadtxt(extrinsic_file) if os.path.exists(extrinsic_file) else np.eye(4)

    elif args.sensor == 'stereo':
        print("Stereo Mode (persistent map)")
        pc_folder = "/home/wiselab/XR_Pipeline/offline_captures/capture_17/foundation_stereo"
        pc_files = sorted(glob.glob(os.path.join(pc_folder, "cloud_*.ply")))
        pc_fps = 15.0
        extrinsic_matrix = np.eye(4)

    elif args.sensor in ['fusion_naive', 'fusion_smart']:
        mode_name = "Naive" if args.sensor == 'fusion_naive' else "Smart"
        print(f"{mode_name} Fusion Mode (persistent maps)")
        lidar_folder = "/home/wiselab/XR_Pipeline/offline_captures/capture_17/lidar/pointclouds"
        pc_files = sorted(glob.glob(os.path.join(lidar_folder, "*.ply")))
        pc_fps = 10.0
        stereo_folder = "/home/wiselab/XR_Pipeline/offline_captures/capture_17/foundation_stereo"
        stereo_files = sorted(glob.glob(os.path.join(stereo_folder, "cloud_*.ply")))
        extrinsic_file = os.path.join("calibration", "extrinsic_lidar_leftBM.txt")
        extrinsic_matrix = np.loadtxt(extrinsic_file) if os.path.exists(extrinsic_file) else np.eye(4)

    # Validate video existence
    if not pc_files:
        print("No point cloud files found. Check paths")
        exit(1)

    cap_l = cv2.VideoCapture(video_path_l)
    if not cap_l.isOpened():
        print(f"Cannot open left video: {video_path_l}")
        print(f"Check working directory: {os.getcwd()}")
        exit(1)

    cap_r = None
    if os.path.exists(video_path_r):
        cap_r = cv2.VideoCapture(video_path_r)
    else:
        print("Right video not found")

    tracker = DemoFeatureTracker(grid_rows=10, grid_cols=3, max_features_per_bucket=40)
    registrator = DepthMapRegistrator(intrinsics)
    motion_estimator = MotionEstimator(intrinsics)
    bundle_adjuster = BundleAdjuster(intrinsics)

    ret, first_frame = cap_l.read()
    if not ret:
        print("Could not read first frame")
        exit(1)
    mask = np.zeros_like(first_frame)

    # State
    video_frame_idx = 0
    use_motion_feedback = True
    current_motion_transform = np.eye(4)
    previous_frame_depths_dict = None

    last_pc_idx = -1
    last_stereo_idx = -1
    cached_point_cloud = None
    cached_stereo_cloud = None
    cumulative_pc_transform  = np.eye(4)

    depths = []
    depth_sources = []
    previous_frame_depths_dict = {}

    # Global pose state (preserved even between bundle adjustments since it seems like bundle adjustment seemed to underestimate rotations)
    global_R = np.eye(3)
    global_t = np.zeros((3, 1))

    # NOTE: Interpretting reported trajectory as just the motion from bundle adjustment between keyframes (per graphic in paper but still not sure how the transform integration works)
    trajectory = [[0.0, 0.0, 0.0]]

    # World pose snapshot taken at the anchor keyframe of each bundle adjustment window
    # Bundle adjustment returns poses relative to this anchor (for each keyframe)
    ba_anchor_R = np.eye(3)
    ba_anchor_t = np.zeros((3, 1))

    print(f"Main loop beginning")
    delay = 0 if args.manual else 1

    # Main loop
    temp_trajectory = [] # Push frame to frame here between bundle adjustments (that way if a final bundle adjustment isn't performed then the trajectory for missing part is still present)
    while True:
        if args.frame is not None and video_frame_idx >= args.frame:
            break

        ret_l, frame_l = cap_l.read()
        if not ret_l:
            break

        frame_r = None
        if cap_r is not None:
            ret_r, frame_r = cap_r.read()
            if not ret_r:
                frame_r = None

        current_pts, previous_pts, ids, tracker_confidences = tracker.process_frame(frame_l, frame_r)
        mask = cv2.addWeighted(mask, 0.85, mask, 0, 0)

        # Point cloud loading
        if args.sensor in ['lidar', 'stereo']:
            pc_idx = int(video_frame_idx * (pc_fps / video_fps))
            if pc_idx != last_pc_idx:
                cached_point_cloud = load_ply_point_cloud(pc_files[pc_idx], extrinsic_matrix) if pc_idx < len(pc_files) else None
                last_pc_idx = pc_idx
                cumulative_pc_transform = np.eye(4)
            else:
                if use_motion_feedback:
                    cumulative_pc_transform = current_motion_transform @ cumulative_pc_transform

        elif args.sensor in ['fusion_naive', 'fusion_smart']:
            stereo_idx = video_frame_idx
            lidar_idx = int(video_frame_idx * (10.0 / video_fps))

            if stereo_idx != last_stereo_idx:
                cached_stereo_cloud = load_ply_point_cloud(stereo_files[stereo_idx], np.eye(4)) if stereo_idx < len(stereo_files) else None
                last_stereo_idx = stereo_idx

            if lidar_idx != last_pc_idx:
                cached_point_cloud = load_ply_point_cloud(pc_files[lidar_idx], extrinsic_matrix) if lidar_idx < len(pc_files) else None
                last_pc_idx = lidar_idx
                cumulative_pc_transform = np.eye(4)
            else:
                if use_motion_feedback:
                    cumulative_pc_transform = current_motion_transform @ cumulative_pc_transform

        # Depth Association
        if previous_pts is not None and current_pts is not None and len(current_pts) > 0:
            T_input = cumulative_pc_transform if use_motion_feedback else None
            confidences = np.ones(len(current_pts), dtype=np.float32)
            depth_sources = ['lidar'] * len(current_pts) # Default for non-fusion modes

            if args.sensor == 'fusion_smart':
                depths, depth_sources = registrator.associate_depth_smart_fusion(
                    current_pts,
                    pc_lidar=cached_point_cloud,
                    pc_stereo=cached_stereo_cloud,
                    T_motion_lidar=T_input,
                    T_motion_stereo=None,
                )
                confidences = np.array([
                    CONFIDENCE_LIDAR  if s == 'lidar'  else
                    CONFIDENCE_STEREO if s == 'stereo' else 0.0
                    for s in depth_sources
                ], dtype=np.float32)

            elif args.sensor == 'fusion_naive':
                depths = registrator.associate_depth_naive_fusion(
                    current_pts,
                    pc_lidar=cached_point_cloud,
                    pc_stereo=cached_stereo_cloud,
                    T_motion=T_input,
                )

            else:
                depths = registrator.associate_depth(
                    current_pts, cached_point_cloud, T_motion=T_input
                )

            # Depths stats
            num_with_depth = int(np.sum([d is not None for d in depths]))
            pct = (num_with_depth / len(current_pts)) * 100
            print(f"Frame {video_frame_idx:04d} | Depths: {num_with_depth:03d}/{len(current_pts):03d} ({pct:.1f}%)")

            previous_frame_depths_dict = {fid: d for fid, d in zip(ids, depths)}

            # Draw tracks
            for i, (new, old) in enumerate(zip(current_pts, previous_pts)):
                a, b = int(new[0, 0]), int(new[0, 1])
                c, d = int(old[0, 0]), int(old[0, 1])
                conf = confidences[i]
                has_depth = depths[i] is not None

                if has_depth:
                    color = (0, int(255 * conf), int(255 * (1 - conf)))
                    mask = cv2.line(mask, (a, b), (c, d), color, 2)
                    frame_l = cv2.circle(frame_l, (a, b), 5, color, -1)
                else:
                    frame_l = cv2.circle(frame_l, (a, b), 4, (0, 0, 255), -1)
        else:
            previous_frame_depths_dict = None
            mask = np.zeros_like(frame_l)

        # Motion estimation
        # We must call add_frame every frame to maintain the 40-frame interval.
        if previous_pts is not None and current_pts is not None and previous_frame_depths_dict is not None:
            # Normal case: estimate motion from correspondences
            high_conf_idx = tracker_confidences > 0.05
            filt_prev_depths = np.array([previous_frame_depths_dict.get(fid, None) for fid in ids], dtype=object)[high_conf_idx]
            R_cam, t_cam = motion_estimator.estimate_motion(previous_pts[high_conf_idx], current_pts[high_conf_idx], filt_prev_depths)
        else:
            # Use constant velocity fallback from the estimator if previous points are not available
            R_cam = rodrigues_formula(motion_estimator.prev_theta).T
            t_cam = -rodrigues_formula(motion_estimator.prev_theta).T @ motion_estimator.prev_t

        # Update live global pose (raw frame-to-frame)
        global_t = global_t + global_R @ t_cam
        global_R = global_R @ R_cam
        temp_trajectory.append([global_t[0, 0], global_t[1, 0], global_t[2, 0]])

        # Bundle Adjustment
        # Pass scene-frame transforms to bundle adjustment
        # BA fires every keyframe_count*keyframe_interval frames and returns refined transformation between the snapshot anchor and each keyframe (used to build reported trajectory see below)
        R_scene_ba = R_cam.T
        t_scene_ba = -(R_cam.T @ t_cam.ravel())

        abs_poses = bundle_adjuster.add_frame(
            R_scene_ba, t_scene_ba,
            ids, current_pts, depths,
            depth_sources=depth_sources,
        )

        # Snapshot anchor world pose exactly when the first keyframe of a fresh window is stored (fires once per window)
        if (len(bundle_adjuster.keyframes) == 1 and bundle_adjuster.frame_count == bundle_adjuster.keyframe_interval):
            ba_anchor_R = global_R.copy()
            ba_anchor_t = global_t.copy()

        if abs_poses is not None:
            print(f"Bundle adjustment fired") # Make sure bundle adjustment lines up at correct frames
            tracker.manual_resample()

            # Bundle adjustment returns absolute scene poses (compared to snapshot anchor positions)
            # NOTE: The transform integration block is not known so we decided to just implement bundle adjustment as the final arbiter of the output (i.e. it just slightly smoothes and straightens the frame to frame and is itself the only thing outputted)
            for abs_R_j, abs_t_j in abs_poses:
                abs_R_j = np.asarray(abs_R_j)
                abs_t_j = np.asarray(abs_t_j).ravel()
                cam_in_anchor = -(abs_R_j.T @ abs_t_j)
                wp = ba_anchor_t + ba_anchor_R @ cam_in_anchor.reshape(3, 1)
                trajectory.append([wp[0, 0], wp[1, 0], wp[2, 0]])

            # Reset temp trajectory after successful bundle adjustment
            temp_trajectory = []

        img = cv2.add(frame_l, mask)
        video_frame_idx += 1

        if args.vis:
            cv2.imshow(f"VO Pipeline - {args.sensor.upper()}", cv2.resize(img, (540, 960)))
            key = cv2.waitKey(delay) & 0xFF
            if key == ord('q'):
                break
            if args.manual:
                while key != 32 and key != ord('q'):
                    key = cv2.waitKey(0) & 0xFF
                if key == ord('q'):
                    break
    
    # Flush anything from the temp trajectory to real trajectory
    trajectory.extend(temp_trajectory)

    # Cleanup video
    cap_l.release()
    if cap_r is not None:
        cap_r.release()
    if args.vis:
        cv2.destroyAllWindows()

    # Trajectory output (keyframe positions only)
    if len(trajectory) > 1:
        print(f"Saving trajectory")

        os.makedirs(os.path.join("results", "trajectories"), exist_ok=True)
        csv_filename = os.path.join("results", "trajectories", f"trajectory_output_{args.sensor}_ba_conference.csv")
        with open(csv_filename, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['X_Right', 'Y_Down', 'Z_Forward'])
            writer.writerows(trajectory)
        print(f"CSV saved to {csv_filename}")

        trajectory_np = np.array(trajectory)

        fig, ax = plt.subplots(figsize=(10, 8))
        points = np.array([trajectory_np[:, 0], trajectory_np[:, 2]]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        norm = plt.Normalize(0, len(trajectory_np))
        lc = LineCollection(segments, cmap='coolwarm', norm=norm, linewidth=2)
        lc.set_array(np.arange(len(trajectory_np)))
        ax.add_collection(lc)
        ax.plot([], [], color='purple', label='Trajectory (keyframes)')

        plt.scatter(trajectory_np[0,  0], trajectory_np[0,  2],
                    color='blue', marker='o', s=150, label='Start', zorder=5)
        plt.scatter(trajectory_np[-1, 0], trajectory_np[-1, 2],
                    color='red',  marker='X', s=150, label='End',   zorder=5)

        plt.title(f"Visual Odometry Trajectory — {args.sensor.capitalize()} (Bird's-Eye, Keyframes Only)")
        plt.xlabel("X (Right) [m]")
        plt.ylabel("Z (Forward) [m]")
        plt.axis('equal')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()

        os.makedirs(os.path.join("results", "plots"), exist_ok=True)
        plot_filename = os.path.join("results", "plots", f"trajectory_plot_{args.sensor}_ba_conference.png")
        plt.savefig(plot_filename, dpi=300)
        print(f"Plot saved to {plot_filename}")

        if args.vis:
            plt.show()
        else:
            plt.close()