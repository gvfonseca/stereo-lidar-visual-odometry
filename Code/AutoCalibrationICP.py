import open3d as o3d
import numpy as np
import argparse
import glob
import copy
import os
import matplotlib.pyplot as plt

def apply_color_option(pcd, mode):
    if mode == 0:
        if not pcd.has_colors():
            colors = np.ones((len(pcd.points), 3))
            pcd.colors = o3d.utility.Vector3dVector(colors)
        return pcd

    n = len(pcd.points)
    colors = np.zeros((n, 3))

    if mode == 1:
        colors[:, 0] = 1.0  # red
    elif mode == 2:
        colors[:, 1] = 1.0  # green
    elif mode == 3:
        colors[:, 2] = 1.0  # blue

    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd

def build_axis_angle_rotation(axis, deg):
    theta = np.deg2rad(deg)
    c = np.cos(theta)
    s = np.sin(theta)

    if axis == "x":
        R = np.array([[1, 0, 0], [0, c, -s], [0, s,  c]])
    elif axis == "y":
        R = np.array([[ c, 0, s], [ 0, 1, 0], [-s, 0, c]])
    elif axis == "z":
        R = np.array([[c, -s, 0], [s,  c, 0], [0,  0, 1]])
    else:
        raise ValueError(f"Unknown axis: {axis}")
    return R

def make_transform_from_rotation(R, center):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = center - R @ center
    return T

def icp_register_animated_single_window(source, target, voxel_size=0.01, max_iter=100, step_iter=1):
    print(f"voxel_size={voxel_size}")

    source_down = source.voxel_down_sample(voxel_size)
    target_down = target.voxel_down_sample(voxel_size)

    source_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    target_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))

    source_down_work = copy.deepcopy(source_down)
    threshold = voxel_size * 3.0
    total_steps = max(1, max_iter // step_iter)

    state = {
        "step": 0, "total_steps": total_steps, "source_down_work": source_down_work,
        "target_down": target_down, "threshold": threshold, "step_iter": step_iter,
        "cumulative_T": np.eye(4), "last_fitness": None, "last_rmse": None, "done": False,
    }

    def animation_callback(vis):
        if state["done"]: return False

        if state["step"] >= state["total_steps"]:
            state["done"] = True
            print("ICP animation finished")
            return False

        step_id = state["step"] + 1
        print(f"ICP batch {step_id}/{state['total_steps']}")

        criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=state["step_iter"])
        result = o3d.pipelines.registration.registration_icp(
            state["source_down_work"], state["target_down"], state["threshold"],
            np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPlane(), criteria
        )

        T = result.transformation
        state["cumulative_T"] = T @ state["cumulative_T"]
        state["last_fitness"] = result.fitness
        state["last_rmse"] = result.inlier_rmse

        print(f"fitness={result.fitness:.4f}, rmse={result.inlier_rmse:.4f}")

        state["source_down_work"].transform(T)
        source.transform(T)
        state["step"] += 1

        vis.update_geometry(source)
        return True

    o3d.visualization.draw_geometries_with_animation_callback([source, target], animation_callback)
    return source, state["cumulative_T"]

def compute_depth_error_profile(source_aligned, target, max_correspondence_distance=0.05, bin_size=0.25):
    src_pts = np.asarray(source_aligned.points)
    tgt_pts = np.asarray(target.points)

    if len(src_pts) == 0 or len(tgt_pts) == 0: return None, None, None

    kdtree = o3d.geometry.KDTreeFlann(target)
    depths, errors = [], []

    for p in src_pts:
        k, idx, dist2 = kdtree.search_knn_vector_3d(p, 1)
        if k == 0: continue
        d = np.sqrt(dist2[0])
        if d > max_correspondence_distance: continue

        q = tgt_pts[idx[0]]
        depths.append(q[2])
        errors.append(d)

    depths, errors = np.array(depths), np.array(errors)
    if depths.size == 0: return None, None, None

    z_min, z_max = depths.min(), depths.max()
    bins = np.arange(z_min, z_max + bin_size, bin_size)
    if bins.size < 2: bins = np.array([z_min, z_max + bin_size])

    bin_indices = np.digitize(depths, bins) - 1
    num_bins = len(bins) - 1
    sum_error = np.zeros(num_bins, dtype=np.float64)
    counts = np.zeros(num_bins, dtype=np.int64)

    for b, e in zip(bin_indices, errors):
        if 0 <= b < num_bins:
            sum_error[b] += e
            counts[b] += 1

    mean_error = np.zeros(num_bins, dtype=np.float64)
    nonzero = counts > 0
    mean_error[nonzero] = sum_error[nonzero] / counts[nonzero]
    mean_error[~nonzero] = np.nan

    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    return bin_centers, mean_error, counts

from matplotlib.colors import LogNorm
def plot_depth_error(bin_centers, mean_error, counts, out_path, title="Error vs Depth"):
    if bin_centers is None or mean_error is None: return
    plt.figure(figsize=(10,6))
    valid = counts > 0
    x = bin_centers[valid]
    y = mean_error[valid] * 100.0   
    c = counts[valid]

    plt.plot(x, y, color="gray", linewidth=1.0, alpha=0.7, zorder=1)
    sc = plt.scatter(x, y, c=c, cmap="viridis", norm=LogNorm(vmin=max(1, np.min(c)), vmax=np.max(c)), s=70, edgecolors="black", linewidths=0.5, zorder=2)

    plt.xlabel("Depth (m)")
    plt.ylabel("Mean depth error (cm)")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.6)
    cb = plt.colorbar(sc)
    cb.set_label("# of Lidar Points")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--icp", type=str, default="true", help="Run ICP alignment with animation")
    parser.add_argument("--rotate", type=str, default="false", help="Apply a manual rotation before ICP")
    parser.add_argument("--rotate_cloud", type=str, default="source", choices=["source", "target"])
    parser.add_argument("--rotate_axis", type=str, default="z", choices=["x", "y", "z"])
    parser.add_argument("--rotate_deg", type=float, default=0.0)
    parser.add_argument("--err_max_corr", type=float, default=0.05)
    parser.add_argument("--err_bin_size", type=float, default=0.25)
    parser.add_argument("--ply_glob", type=str, default="*.ply")
    args = parser.parse_args()

    run_icp = args.icp.lower() == "true"
    do_rotate = args.rotate.lower() == "true"

    ply_files = sorted(glob.glob(args.ply_glob, recursive=True))
    if len(ply_files) < 2:
        print("Need at least two PLY files")
        return

    print("PLY files found")
    for i, f in enumerate(ply_files): print(f"[{i}] {f}")
    
    idx_source = int(input("Select LiDAR point cloud: "))
    idx_target = int(input("Select Stereo point cloud: "))

    file_source = ply_files[idx_source]
    file_target = ply_files[idx_target]

    src_name = os.path.splitext(os.path.basename(file_source))[0]
    tgt_name = os.path.splitext(os.path.basename(file_target))[0]
    out_fname = f"extrinsic_{src_name}_to_{tgt_name}.txt"
    out_plot = f"count_vs_depth_{src_name}_to_{tgt_name}.png"

    print("\nColor modes: 0: original, 1: red, 2: green, 3: blue")
    color_mode_source = int(input("Color mode for LiDAR: "))
    color_mode_target = int(input("Color mode for Stereo: "))

    source = o3d.io.read_point_cloud(file_source)
    target = o3d.io.read_point_cloud(file_target)

    source = apply_color_option(source, color_mode_source)
    target = apply_color_option(target, color_mode_target)

    Ms = np.eye(4)
    Mt = np.eye(4)

    if do_rotate and abs(args.rotate_deg) > 1e-8:
        R = build_axis_angle_rotation(args.rotate_axis, args.rotate_deg)
        if args.rotate_cloud == "source":
            center = source.get_center()
            T = make_transform_from_rotation(R, center)
            source.rotate(R, center=center)
            Ms = T @ Ms
        else:
            center = target.get_center()
            T = make_transform_from_rotation(R, center)
            target.rotate(R, center=center)
            Mt = T @ Mt

    T_icp = np.eye(4)
    if run_icp:
        source_aligned, T_icp = icp_register_animated_single_window(
            source, target, voxel_size=0.05, max_iter=500, step_iter=5
        )
    else:
        o3d.visualization.draw_geometries([source, target])
        source_aligned = source

    Mt_inv = np.linalg.inv(Mt)
    T_total = Mt_inv @ T_icp @ Ms
    R_total = T_total[:3, :3]
    t_total = T_total[:3, 3]

    print(T_total)
    np.savetxt(out_fname, T_total, fmt="%.9f")
    print(f"Saved extrinsic matrix to: {out_fname}")

    bin_centers, mean_error, counts = compute_depth_error_profile(
        source_aligned, target, max_correspondence_distance=args.err_max_corr, bin_size=args.err_bin_size
    )
    plot_depth_error(bin_centers, mean_error, counts, out_plot)

if __name__ == "__main__":
    main()