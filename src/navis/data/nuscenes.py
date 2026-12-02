"""nuScenes sensor-setup and label constants shared by datasets, synthetic data and model configs."""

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

# Category-name prefix -> class of the nuScenes detection benchmark (same mapping as mmdet3d's
# NuScenesDataset). Categories matching no prefix (emergency vehicles, animals, debris, ...) and the
# pedestrian sub-categories below are not detection classes.
NUSCENES_DETECTION_PREFIXES: tuple[tuple[str, str], ...] = (
    ("vehicle.car", "car"),
    ("vehicle.truck", "truck"),
    ("vehicle.bus", "bus"),
    ("vehicle.trailer", "trailer"),
    ("vehicle.construction", "construction_vehicle"),
    ("vehicle.motorcycle", "motorcycle"),
    ("vehicle.bicycle", "bicycle"),
    ("human.pedestrian", "pedestrian"),
    ("movable_object.trafficcone", "traffic_cone"),
    ("movable_object.barrier", "barrier"),
)
NUSCENES_DETECTION_CLASSES: tuple[str, ...] = tuple(c for _, c in NUSCENES_DETECTION_PREFIXES)
_NON_DETECTION_PEDESTRIANS = ("stroller", "wheelchair", "personal_mobility")


def detection_class(category_name: str) -> str | None:
    """Detection class of a nuScenes category name, or ``None`` if it is not one."""
    if any(x in category_name for x in _NON_DETECTION_PEDESTRIANS):
        return None
    for prefix, cls in NUSCENES_DETECTION_PREFIXES:
        if category_name.startswith(prefix):
            return cls
    return None
