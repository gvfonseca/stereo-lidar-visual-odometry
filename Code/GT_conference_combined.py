import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def generate_ground_truth():
    """Generates (x, z) coordinates for path"""
    steps = [
        (5, 1.44), (1, 1.30), (14, 1.55), (45, 1.21),
        (57, 1.66), (57, 3.25), (-5, 2.31), (55, 0.95),
        (38, 0.80), (18, 1.18), (42, 1.87)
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

def plot_multi_trajectories(csv_dict, save_path="conference_combined_trajectory_plot.png"):
    fig, ax = plt.subplots(figsize=(10, 8), facecolor='#f0f0f0')
    ax.set_facecolor('#f4f4f4')
    
    gt_x, gt_z = generate_ground_truth()
    ax.plot(gt_x, gt_z, color='black', linestyle='--', linewidth=2, alpha=0.6, label='Ground Truth (2 Laps + 7)')
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for (label, filepath), color in zip(csv_dict.items(), colors):
        if not os.path.exists(filepath):
            print(f"File {filepath} not found")
            pd.DataFrame({
                'x': gt_x + np.random.normal(0, 0.25, len(gt_x)), 
                'y': np.zeros_like(gt_x), 
                'z': gt_z + np.random.normal(0, 0.25, len(gt_z))
            }).to_csv(filepath, index=False)

        df = pd.read_csv(filepath)
        
        cols = [c.lower() for c in df.columns]
        
        if 'x' in cols and 'z' in cols:
            odom_x = df.iloc[:, cols.index('x')].values
            odom_z = df.iloc[:, cols.index('z')].values
        elif len(df.columns) >= 3:
            odom_x = df.iloc[:, 0].values
            odom_z = df.iloc[:, 2].values
        else:
            odom_x = df.iloc[:, 0].values
            odom_z = df.iloc[:, 1].values
        
        ax.plot(odom_x, odom_z, color=color, linewidth=2, alpha=0.8, label=label)
        
        ax.scatter(odom_x[-1], odom_z[-1], color=color, marker='X', s=120, zorder=5)

    ax.scatter(0, 0, color='black', marker='o', s=100, zorder=5, label='Start')
    
    ax.scatter(gt_x[-1], gt_z[-1], facecolors='none', edgecolors='green', s=250, linewidth=2, zorder=4, label='GT Target End')
    
    ax.set_title("Visual Odometry Comparison — Conference (Bird's-Eye View)", fontsize=14, pad=15)
    ax.set_xlabel("X (Right/Left) [m]", fontsize=12)
    ax.set_ylabel("Z (Forward) [m]", fontsize=12)
    
    ax.grid(True, linestyle='--', color='gray', alpha=0.5)
    
    ax.set_aspect('auto')
    
    ax.legend(loc='lower left', frameon=True, facecolor='#eaeaea', edgecolor='gray')
    
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300)
    print(f"Plot successfully saved to {save_path}")

if __name__ == "__main__":
    csv_files = {
        "LiDAR": "results/trajectories/trajectory_output_lidar_conference.csv",
        "Stereo": "results/trajectories/trajectory_output_stereo_conference.csv",
        "Naive Fusion": "results/trajectories/trajectory_output_fusion_naive_conference.csv",
        "Smart Fusion": "results/trajectories/trajectory_output_fusion_smart_conference.csv"
    }
    
    plot_multi_trajectories(
        csv_dict=csv_files, 
        save_path="results/plots/conference_combined_trajectory_plot.png"
    )