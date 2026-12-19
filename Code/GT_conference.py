import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import os

def generate_ground_truth():
    """Generates (x, z) coordinates for path."""
    steps = [
        (5, 1.44), (1, 1.30), (14, 1.55), (45, 1.21),
        (67, 1.26), (47, 3.25), (-3, 2.31), (55, 0.95),
        (38, 0.80), (18, 1.08), (42, 1.27)
    ]
    
    x_base, z_base = [0.0], [0.0]
    
    current_heading = np.pi / 2 
    
    for angle_deg, dist_m in steps:
        current_heading += np.radians(angle_deg)
        new_x = x_base[-1] + dist_m * np.cos(current_heading)
        new_z = z_base[-1] + dist_m * np.sin(current_heading)
        
        x_base.append(new_x)
        z_base.append(new_z)
        
    x_base.append(0.0)
    z_base.append(0.0)
    
    full_x = list(x_base)
    full_z = list(z_base)
    
    full_x.extend(x_base[1:])
    full_z.extend(z_base[1:])

    full_x.extend(x_base[1:8])
    full_z.extend(z_base[1:8])
    
    return np.array(full_x), np.array(full_z)

def plot_trajectory(csv_filepath="trajectory_output_lidar.csv", save_path="trajectory_plot.png"):
    fig, ax = plt.subplots(figsize=(10, 8), facecolor='#f0f0f0')
    ax.set_facecolor('#f4f4f4')
    
    gt_x, gt_z = generate_ground_truth()
    ax.plot(gt_x, gt_z, color='black', linestyle='--', linewidth=2, alpha=0.6, label='Ground Truth')
    
    if not os.path.exists(csv_filepath):
        print(f"File {csv_filepath} not found")
        pd.DataFrame({'x': gt_x, 'y': np.zeros_like(gt_x), 'z': gt_z}).to_csv(csv_filepath, index=False)

    df = pd.read_csv(csv_filepath)
    
    cols = [c.lower() for c in df.columns]
    
    if 'x' in cols and 'z' in cols:
        odom_x = df.iloc[:, cols.index('x')].values
        odom_z = df.iloc[:, cols.index('z')].values
    elif len(df.columns) >= 3:
        print(f"Columns 'x' and 'z' not found by name\nUsing column index 0 ({df.columns[0]}) for X and index 2 ({df.columns[2]}) for Z")
        odom_x = df.iloc[:, 0].values
        odom_z = df.iloc[:, 2].values
    else:
        print(f"Not enough columns found")
        odom_x = df.iloc[:, 0].values
        odom_z = df.iloc[:, 1].values
    
    points = np.array([odom_x, odom_z]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    
    norm = plt.Normalize(0, len(odom_x))
    lc = LineCollection(segments, cmap='coolwarm', norm=norm, linewidth=2)
    lc.set_array(np.arange(len(odom_x)))
    ax.add_collection(lc)
    
    ax.plot([], [], color='purple', label='Trajectory')
    
    ax.scatter(odom_x[0], odom_z[0], color='blue', s=100, zorder=5, label='Start')
    ax.scatter(odom_x[-1], odom_z[-1], color='red', marker='X', s=120, zorder=5, label='End')
    
    ax.scatter(gt_x[-1], gt_z[-1], facecolors='none', edgecolors='green', s=250, linewidth=2, zorder=4, label='GT End')
    
    ax.set_xlabel("X (Right/Left) [m]", fontsize=12)
    ax.set_ylabel("Z (Forward) [m]", fontsize=12)
    
    ax.grid(True, linestyle='--', color='gray', alpha=0.5)
    ax.set_aspect('equal', adjustable='box')
    
    ax.legend(loc='upper right', frameon=True, facecolor='#eaeaea', edgecolor='gray')
    
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    print(f"Plot successfully saved to {save_path}")

if __name__ == "__main__":
    plot_trajectory(
        csv_filepath="results/trajectories/trajectory_output_fusion_smart_ba_conference.csv", 
        save_path="results/plots/conference_fusion_smart_trajectory_plot_ba.png"
    )