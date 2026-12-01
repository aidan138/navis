"""Interchangeable ViDAR History Encoders (images -> BEV, recurrent over the history queue).

* :class:`BEVFormerHistoryEncoder`: ViDAR's default (deformable attention lifting).
* :class:`SimpleBEVHistoryEncoder`: Simple-BEV's parameter-free bilinear lifting.
"""

from navis.models.vidar.encoders.base import BEVEncoder, FrameGeometry
from navis.models.vidar.encoders.bevformer import BEVFormerHistoryEncoder
from navis.models.vidar.encoders.simplebev import SimpleBEVHistoryEncoder, SimpleBEVNeck

__all__ = [
    "BEVEncoder",
    "BEVFormerHistoryEncoder",
    "FrameGeometry",
    "SimpleBEVHistoryEncoder",
    "SimpleBEVNeck",
]
