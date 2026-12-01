"""ViDAR's nuScenes dataset restricted to a subset of cameras.

``CustomNuScenesDataset.get_data_info`` builds img_filename / lidar2img / cam_intrinsic / lidar2cam
by looping over ``info['cams']``, so filtering that dict is enough. Future LiDAR (``gt_points``)
is untouched: the forecasting target stays full 360 degrees.
"""

from mmdet.datasets import DATASETS
from projects.mmdet3d_plugin.datasets import NuScenesViDARDatasetV1


@DATASETS.register_module()
class NuScenesViDARSubsetDataset(NuScenesViDARDatasetV1):
    def __init__(self, *args, camera_names=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.camera_names = list(camera_names) if camera_names else None
        if not self.camera_names:
            return
        keep = set(self.camera_names)
        for info in self.data_infos:
            missing = keep - set(info["cams"])
            if missing:
                raise KeyError(f"cameras {sorted(missing)} not in info for token {info['token']}")
            # Keep the info's own (canonical) order so cams_embeds rows stay aligned.
            info["cams"] = {k: v for k, v in info["cams"].items() if k in keep}
