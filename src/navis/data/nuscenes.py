"""nuScenes sensor-setup constants shared by datasets, synthetic data and model configs."""

from __future__ import annotations

# (x_min, y_min, z_min, x_max, y_max, z_max) in LiDAR coordinates, as used by BEVFormer / ViDAR.
NUSCENES_PC_RANGE = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0)
NUSCENES_IMAGE_HW = (900, 1600)
NUSCENES_PADDED_HW = (928, 1600)  # padded to a multiple of 32
NUSCENES_POINTS_PER_SWEEP = 34720
# name, yaw (deg, counter-clockwise from forward), focal length (px at 1600x900).
# Order is the camera order of the ViDAR/BEVFormer info files (rows of ``cams_embeds``).
NUSCENES_CAMERAS: tuple[tuple[str, float, float], ...] = (
    ("CAM_FRONT", 0.0, 1266.4),
    ("CAM_FRONT_RIGHT", -55.0, 1260.8),
    ("CAM_FRONT_LEFT", 55.0, 1272.6),
    ("CAM_BACK", 180.0, 809.2),
    ("CAM_BACK_LEFT", 110.0, 1256.7),
    ("CAM_BACK_RIGHT", -110.0, 1259.5),
)
