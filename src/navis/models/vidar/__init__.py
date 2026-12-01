"""ViDAR (Yang et al., "Visual Point Cloud Forecasting enables Scalable Autonomous Driving", CVPR 2024)
ported from ``third_party/ViDAR`` (OpenDriveLab, Apache-2.0, submodule commit 4d773e6) to plain
PyTorch: no mmcv / mmdet / mmdet3d / compiled extensions.

Paper -> code map:

* Sec. 3.1 History Encoder: :mod:`.backbone` (ResNet), then one of :mod:`.encoders`:
  - :mod:`.encoders.bevformer` (released ViDAR): :mod:`.neck` (FPN) + BEVFormer, :mod:`.attention`
  - :mod:`.encoders.simplebev` (variant): Simple-BEV bilinear lifting + BEV ResNet
* Sec. 3.2 Latent Rendering: :mod:`.latent_rendering`
* Sec. 3.3 Future Decoder: :mod:`.future_decoder`
* Eq. 1 Projection: :mod:`.occupancy_head`; ray casting: :mod:`.rendering`
* Eq. 7 loss (+ dense Chamfer loss from the code): :mod:`.loss`
* Detector glue (history recurrence, auto-regressive rollout): :mod:`.model`

Inputs are :class:`navis.data.SurroundViewSequence` batches (see
:func:`navis.data.synthetic_nuscenes_batch` for a synthetic one).
"""

from navis.models.vidar.build import (
    build_backbone,
    build_future_predictor,
    build_history_encoder,
    build_latent_rendering,
    build_loss,
    build_neck,
    build_occupancy_head,
    build_vidar,
    build_vidar_simplebev,
)
from navis.models.vidar.config import ViDARConfig
from navis.models.vidar.model import ViDAR, ViDARPrediction

__all__ = [
    "ViDAR",
    "ViDARConfig",
    "ViDARPrediction",
    "build_backbone",
    "build_future_predictor",
    "build_history_encoder",
    "build_latent_rendering",
    "build_loss",
    "build_neck",
    "build_occupancy_head",
    "build_vidar",
    "build_vidar_simplebev",
]
