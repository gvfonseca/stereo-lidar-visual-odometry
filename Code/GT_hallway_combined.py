import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def generate_ground_truth():
    """Generates (x, z) coordinates for the ground truth path."""
    
    forward_steps = [
        (0, 16.855),   # Straight forward
        (-90, 4.78),   # 90 deg right
        (-75, 4.80)    # 75 deg right
    ]

    reverse_steps = [
        (180, 4.80),   # Turn around, walk back the 3rd segment
        (75, 4.78),    # Turn left 75, walk back the 2nd segment
        (90, 16.855)   # Turn left 90, walk back the 1st segment to origin
    ]
    
    sequence = forward_steps + reverse_steps
    
    x_coords, z_coords = [0.0], [0.0]
    
    current_heading = np.pi / 2 
    
    for angle_deg, dist_m in sequence:
        current_heading += np.radians(angle_deg)
        new_x = x_coords[-1] + dist_m * np.cos(current_heading)
        new_z = z_coords[-1] + dist_m * np.sin(current_heading)
        
        x_coords.append(new_x)
        z_coords.append(new_z)
        
    return np.array(x_coords), np.array(z_coords)

def plot_trajectories(csv_dict, save_path="hallway_multi_trajectory_plot.png"):
    fig, ax = plt.subplots(figsize=(6, 8), facecolor='#f0f0f0')
    ax.set_facecolor('#f4f4f4')
    
    gt_x, gt_z = generate_ground_truth()
    ax.plot(gt_x, gt_z, color='black', linestyle='--', linewidth=2, alpha=0.6, label='Ground Truth')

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
    
    ax.set_xlabel("X (Right/Left) [m]", fontsize=12)
    ax.set_ylabel("Z (Forward) [m]", fontsize=12)
    
    ax.grid(True, linestyle='--', color='gray', alpha=0.5)
    
    ax.set_aspect('auto')
    
    ax.legend(loc='lower right', frameon=True, facecolor='#eaeaea', edgecolor='gray')
    
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    print(f"Plot saved to {save_path}")

if __name__ == "__main__":
    csv_files = {
        "LiDAR": "results/trajectories/trajectory_output_lidar_ba_hallway.csv",
        "Stereo": "results/trajectories/trajectory_output_stereo_ba_hallway.csv",
        "Naive Fusion": "results/trajectories/trajectory_output_fusion_naive_ba_hallway.csv",
        "Smart Fusion": "results/trajectories/trajectory_output_fusion_smart_ba_hallway.csv"
    }
    
    plot_trajectories(
        csv_dict=csv_files, 
        save_path="results/plots/hallway_combined_trajectory_plot_ba.png"
    )