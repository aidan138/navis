"""ViDAR detector that also works with a single camera."""

from mmdet.models import DETECTORS
from projects.mmdet3d_plugin.bevformer.detectors.vidar import ViDAR


@DETECTORS.register_module()
class ViDARSubset(ViDAR):
    def extract_img_feat(self, img, img_metas, len_queue=None):
        # ViDAR calls img.squeeze_() when B == 1, which also drops the camera dim when N == 1.
        # Flattening to [1, C, H, W] skips that branch; the parent then reshapes back to [1, 1, ...].
        if img is not None and img.dim() == 5 and img.size(0) == 1 and img.size(1) == 1:
            img = img.flatten(0, 1)
        return super().extract_img_feat(img, img_metas, len_queue=len_queue)
