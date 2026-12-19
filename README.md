<div align="center">

# Stereo Visual Odometry with FoundationStereo Depth and a LiDAR Baseline

**Gustavo Fonseca · Ethan Crook**

16-833 Robot Localization and Mapping · Carnegie Mellon University · Fall 2026

[📄 Final Report (PDF)](report/root.pdf) · [📚 Original Paper (Zhang et al., 2017)](docs/Zhang17auro.pdf) · [🛠️ Setup & Usage](#setup)

![Python](https://img.shields.io/badge/python-3.x-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Open3D](https://img.shields.io/badge/Open3D-point%20clouds-lightgrey)
![SciPy](https://img.shields.io/badge/SciPy-least__squares-8CAAE6?logo=scipy&logoColor=white)

<img src="report/hallway_combined_trajectory_plot.png" width="420" alt="CIC Atrium trajectories for all four depth sources against ground truth">

<sub>All four depth sources tracking the CIC Atrium loop without loop closure.</sub>

</div>

---

## Overview

Monocular visual odometry recovers motion only up to scale. Depth fixes that, but in open environments a LiDAR returns very little of it. This project re-implements the depth-enhanced visual odometry pipeline of [Zhang, Kaess & Singh (2017)](docs/Zhang17auro.pdf) and extends it to take **dense point clouds from stereo images, produced by [FoundationStereo](https://github.com/NVlabs/FoundationStereo)**, in place of LiDAR or alongside it.

We compare four depth sources on our own data, collected around the CMU campus:

| Mode | Depth source |
|---|---|
| **LiDAR** | LiDAR point clouds only (baseline, replicating the original paper) |
| **Stereo** | FoundationStereo point clouds only, no LiDAR |
| **Naive Fusion** | LiDAR and stereo clouds concatenated into one cloud |
| **Smart Fusion** | LiDAR first; stereo depth as a lower-confidence fallback when LiDAR has none for a feature |

## Pipeline

<p align="center">
  <img src="report/BlockDiagram.png" width="720" alt="Block diagram of the visual odometry pipeline">
</p>

| Block | File | What it does |
|---|---|---|
| Feature Tracking | [`FeatureTracking.py`](Code/FeatureTracking.py) | Harris / Shi-Tomasi corners tracked with Lucas-Kanade optical flow |
| Depth Map Registration | [`DepthMapRegistration.py`](Code/DepthMapRegistration.py) | Projects the point cloud into the image and assigns each feature a depth from a lookup table |
| Frame-to-Frame Motion | [`MotionEstimation.py`](Code/MotionEstimation.py) | Builds residuals for features with and without depth, then solves for rotation and translation with bi-square-weighted Levenberg-Marquardt |
| Bundle Adjustment | [`BundleAdjustment.py`](Code/BundleAdjustment.py) | Refines motion over 8-keyframe windows (one keyframe every 5 frames) |
| Main loop | [`main.py`](Code/main.py) | Runs the blocks in sequence for the chosen depth source and writes the trajectory |
| Extrinsic calibration | [`AutoCalibrationICP.py`](Code/AutoCalibrationICP.py) | Aligns LiDAR to the left camera with ICP |

### Hardware

<table>
<tr>
<td width="45%"><img src="report/LiDAR_rig.jpg" alt="Stereo camera and LiDAR rig"></td>
<td>

- **Stereo cameras:** 3840×2160, 8 mm fisheye (180° FOV), 20 cm baseline (about 10 m of reliable stereo depth). Recorded at 1080p, 30 FPS.
- **LiDAR:** 360° × 180° field of view, about 20 m range (about 45 m on 80%-reflective targets).
- **Compute:** NVIDIA Jetson Thor, mounted on a push cart.
- **Calibration:** checkerboard intrinsics (Zhang's method, Brown-Conrady model), ChArUco stereo extrinsics, fisheye rectification.

<sub>Rig provided by Professor Anthony Rowe's lab.</sub>

</td>
</tr>
</table>

### Feature depth association

<table>
<tr>
<td align="center" width="33%"><img src="report/feature_lidar.png" alt="Features tracked with LiDAR depth"><br><sub><b>LiDAR input.</b> Green: feature with depth. Red: no depth.</sub></td>
<td align="center" width="33%"><img src="report/feature_stereo.png" alt="Features tracked with stereo depth"><br><sub><b>Stereo input.</b> FoundationStereo assigns (wrong) depth to features seen through the window.</sub></td>
<td align="center" width="33%"><img src="report/lidar_check.png" alt="Feature depths overlaid on the LiDAR cloud"><br><sub><b>Sanity check.</b> Features with depth (red) land on the LiDAR points (gray).</sub></td>
</tr>
</table>

## Results

We evaluated three environments that mirror the test cases in the original paper. Ground truth comes from tape measurements (conference room, atrium) and GPS waypoints (outdoors), so the comparisons are mainly qualitative.

### 1. Small indoor: CIC conference room

2.75 laps around an oval table. LiDAR tracks well, with a little drift each lap. Stereo-only drifts badly: the room has a large window, and FoundationStereo, like most stereo models, can't reason about glass, so features on buildings outside get unreliable depths. Smart Fusion comes close to LiDAR.

<table>
<tr><th></th><th>LiDAR</th><th>Stereo</th><th>Naive Fusion</th><th>Smart Fusion</th></tr>
<tr>
<th>No BA</th>
<td><img src="report/conference_lidar_trajectory_plot.png" alt="Conference room, LiDAR, no bundle adjustment"></td>
<td><img src="report/conference_stereo_trajectory_plot.png" alt="Conference room, stereo, no bundle adjustment"></td>
<td><img src="report/conference_fusion_naive_trajectory_plot.png" alt="Conference room, naive fusion, no bundle adjustment"></td>
<td><img src="report/conference_fusion_smart_trajectory_plot.png" alt="Conference room, smart fusion, no bundle adjustment"></td>
</tr>
<tr>
<th>With BA</th>
<td><img src="report/conference_lidar_trajectory_plot_ba.png" alt="Conference room, LiDAR, with bundle adjustment"></td>
<td><img src="report/conference_stereo_trajectory_plot_ba.png" alt="Conference room, stereo, with bundle adjustment"></td>
<td><img src="report/conference_fusion_naive_trajectory_plot_ba.png" alt="Conference room, naive fusion, with bundle adjustment"></td>
<td><img src="report/conference_fusion_smart_trajectory_plot_ba.png" alt="Conference room, smart fusion, with bundle adjustment"></td>
</tr>
</table>

### 2. Open indoor: CIC atrium

We followed the metal railings out and walked back facing the opposite direction. All four modes do well. Smart Fusion ends closest to the start, and stereo-only slightly beats LiDAR, probably because the reflective railings degrade the LiDAR returns. Bundle adjustment was tuned for LiDAR, and it hurts stereo here.

<table>
<tr><th>Without bundle adjustment</th><th>With bundle adjustment</th></tr>
<tr>
<td><img src="report/hallway_combined_trajectory_plot.png" alt="CIC atrium, all modes, no bundle adjustment"></td>
<td><img src="report/hallway_combined_trajectory_plot_ba.png" alt="CIC atrium, all modes, with bundle adjustment"></td>
</tr>
</table>

### 3. Open outdoor: GHC paved loop

With a 20 cm baseline, stereo depth is reliable only to about 10 m, so outdoors most stereo depths fall on a featureless path and the scale drifts, as the original paper reports for sparse-depth scenes. LiDAR stays close to the GPS ground truth with no loop closure. Both fusion modes inherit the stereo drift.

<table>
<tr><th>Without bundle adjustment</th><th>With bundle adjustment</th></tr>
<tr>
<td><img src="report/outside_combined_trajectory_plot.png" alt="GHC outdoor loop, all modes, no bundle adjustment"></td>
<td><img src="report/outside_combined_trajectory_plot_ba.png" alt="GHC outdoor loop, all modes, with bundle adjustment"></td>
</tr>
</table>

### Takeaways

- The LiDAR baseline reproduces the behavior of Zhang et al. (2017) in all three environments.
- FoundationStereo depth improves the large indoor scene, and Smart Fusion is the most robust way to use it.
- Stereo breaks down at transparent surfaces (glass) and beyond its roughly 10 m range outdoors.
- Bundle adjustment (depth term removed, tuned on LiDAR) smooths LiDAR and fusion trajectories but needs separate tuning for stereo.

See the [full report](report/root.pdf) for the method details, the frame-to-frame motion algorithm, and future work.

---

<a id="setup"></a>
## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (source venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

Dependencies: `opencv-python`, `numpy`, `scipy`, `open3d`, `matplotlib`.

### Data

The data is not tracked in git (about 100 GB per 3-minute capture).

> 📬 **Want the data?** Please email **[gvfonseca2003@gmail.com](mailto:gvfonseca2003@gmail.com)** for access.

Once you have it, set up `data/` like this:

```
data/
├── FoundationStereo/   # stereo-generated .ply files (rename the results/ folder from the .zip to this)
├── ICP/                # (optional) point clouds for ICP calibration
├── lidar/              # raw LiDAR .ply files
└── video/              # rectified camera video, e.g. left_rectified.mp4
```

## Usage

> Run every script from the **repository root** so the relative paths to `data/` resolve.

**1. Extrinsic calibration (LiDAR → camera)**

```bash
python Code/AutoCalibrationICP.py --ply_glob "data/ICP/*.ply"
```

This writes an `extrinsic_<source>_to_<target>.txt` matrix. Save it as `calibration/extrinsic_lidar_leftBM.txt`, where the main pipeline loads it for the LiDAR and fusion modes. The calibrated matrix we used is already there.

**2. Run the odometry pipeline** with one of the four depth sources:

```bash
python Code/main.py --sensor lidar          # LiDAR only (uses the ICP extrinsic)
python Code/main.py --sensor stereo         # FoundationStereo only (native camera frame)
python Code/main.py --sensor fusion_naive   # concatenated LiDAR + stereo
python Code/main.py --sensor fusion_smart   # LiDAR first, stereo fallback
```

The trajectory is saved to `results/trajectories/` and a bird's-eye plot to `results/plots/`.

**3. Compare against ground truth.** The `Code/GT_*.py` scripts (`GT_conference*.py`, `GT_hallway_combined.py`, `GT_outside_combined.py`) read trajectories from `results/trajectories/`, plot them against each environment's ground truth, and save the figures to `results/plots/`. To compare different runs, change the CSV names at the bottom of each script.

```bash
python Code/GT_hallway_combined.py
```

## Repository structure

```
├── Code/
│   ├── main.py                     # pipeline entry point
│   ├── FeatureTracking.py
│   ├── DepthMapRegistration.py
│   ├── MotionEstimation.py
│   ├── BundleAdjustment.py
│   ├── AutoCalibrationICP.py
│   └── GT_*.py                     # ground-truth comparison plots
├── results/
│   ├── trajectories/               # trajectory CSVs: 4 modes × 3 scenes, with and without BA
│   ├── plots/                      # trajectory plots used in the report
│   └── ground_truth/               # GPS waypoints for the outdoor loop
├── calibration/
│   └── extrinsic_lidar_leftBM.txt  # LiDAR → left camera extrinsic
├── report/                         # final report: LaTeX source, figures, compiled PDF
├── docs/
│   └── Zhang17auro.pdf             # the paper we replicate
├── data/                           # not tracked; see Data above
└── requirements.txt
```

## References

1. J. Zhang, M. Kaess, S. Singh. *A real-time method for depth enhanced visual odometry.* Autonomous Robots, 2017.
2. J. Zhang, S. Singh. *Visual-lidar odometry and mapping: Low-drift, robust, and fast.* ICRA, 2015.
3. B. Wen et al. *FoundationStereo: Zero-shot stereo matching.* CVPR, 2025.
4. B. Wen, S. Dewan, S. Birchfield. *Fast-FoundationStereo: Real-time zero-shot stereo matching.* arXiv:2512.11130, 2025.
5. F. Fraundorfer, D. Scaramuzza. *Visual odometry: Part I.* IEEE RAM, 2011.
