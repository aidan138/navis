"""navis extensions to ViDAR (mmdet3d plugin).

Runs inside the ViDAR env (Python 3.8, mmcv-full 1.4): never import ``navis`` from here.
Loaded through ``custom_imports=dict(imports=['vidar_ext'])`` in generated configs.
"""

from . import datasets, models  # noqa: F401  (registers modules)
