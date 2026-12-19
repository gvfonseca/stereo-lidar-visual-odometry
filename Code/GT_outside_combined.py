import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import os

def latlon_to_local_meters(lats, lons):
    """Converts GPS Latitude/Longitude to local X (East), Z (North) in meters."""
    R = 6378137.0  
    
    # first point as the origin
    lat0 = np.radians(lats.iloc[0])
    lon0 = np.radians(lons.iloc[0])
    
    x = R * np.cos(lat0) * (np.radians(lons) - lon0)
    z = R * (np.radians(lats) - lat0)
    
    return x.values, z.values

def plot_multi_trajectories(survey_csv_path, csv_dict, save_path="combined_plot.png", manual_rotation_deg=0):
    fig, ax = plt.subplots(figsize=(10, 8), facecolor='#f0f0f0')
    ax.set_facecolor('#f4f4f4')
    
    if not os.path.exists(survey_csv_path):
        print(f"Survey CSV not found at {survey_csv_path}")
        return
        
    survey_df = pd.read_csv(survey_csv_path)
    
    if 'Latitude' in survey_df.columns and 'Longitude' in survey_df.columns:
        gt_x, gt_z = latlon_to_local_meters(survey_df['Latitude'], survey_df['Longitude'])
    else:
        print("Latitude/Longitude columns not found")
        gt_x, gt_z = survey_df.iloc[:, 0].values, survey_df.iloc[:, 1].values
        
    ax.plot(gt_x, gt_z, color='black', linestyle='--', linewidth=2, alpha=0.6, label='Survey Points (Ground Truth)')
    
    for i in range(len(gt_x)):
        ax.scatter(gt_x[i], gt_z[i], color='black', s=40, zorder=4)
        ax.text(gt_x[i], gt_z[i], f' Pt {i+1}', fontsize=9, ha='left', va='bottom', color='black')
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for (label, filepath), color in zip(csv_dict.items(), colors):
        if not os.path.exists(filepath):
            print(f"File {filepath} not found")
            pd.DataFrame({'x': gt_x, 'y': np.zeros_like(gt_x), 'z': gt_z}).to_csv(filepath, index=False)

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
                    
        odom_x = odom_x - odom_x[0]
        odom_z = odom_z - odom_z[0]
        
        rotation_angle_rad = math.radians(manual_rotation_deg)
        
        if rotation_angle_rad != 0:
            x_rot = odom_x * np.cos(rotation_angle_rad) - odom_z * np.sin(rotation_angle_rad)
            z_rot = odom_x * np.sin(rotation_angle_rad) + odom_z * np.cos(rotation_angle_rad)
            odom_x, odom_z = x_rot, z_rot
            
        odom_x = odom_x + gt_x[0]
        odom_z = odom_z + gt_z[0]
        
        ax.plot(odom_x, odom_z, color=color, linewidth=2, alpha=0.8, label=label)
        
        ax.scatter(odom_x[-1], odom_z[-1], color=color, marker='X', s=120, zorder=5)

    ax.scatter(gt_x[0], gt_z[0], color='black', marker='o', s=100, zorder=5, label='Start')
    
    ax.set_xlabel("Local X (East/West) [m]", fontsize=12)
    ax.set_ylabel("Local Z (North/South) [m]", fontsize=12)
    
    ax.grid(True, linestyle='--', color='gray', alpha=0.5)
    
    ax.set_aspect('auto')
    ax.legend(loc='upper right', frameon=True, facecolor='#eaeaea', edgecolor='gray')
    
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    print(f"Plot successfully saved to {save_path}")


if __name__ == "__main__":
    csv_files = {
        "LiDAR": "results/trajectories/trajectory_output_lidar_ba_outside.csv",
        "Stereo": "results/trajectories/trajectory_output_stereo_ba_outside.csv",
        "Naive Fusion": "results/trajectories/trajectory_output_fusion_naive_ba_outside.csv",
        "Smart Fusion": "results/trajectories/trajectory_output_fusion_smart_ba_outside.csv"
    }
    
    plot_multi_trajectories(
        survey_csv_path="results/ground_truth/outside_ground_truth.csv",
        csv_dict=csv_files, 
        save_path="results/plots/outside_combined_trajectory_plot_ba.png",
        manual_rotation_deg=-125 # Change this value to rotate all trajectories manually
    )