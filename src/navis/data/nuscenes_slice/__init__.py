"""Representative nuScenes slices: pick scenes, fetch only their files, write devkit-loadable metadata.

Pipeline (CLIs in ``scripts/``): ``select_slice.py`` -> ``fetch_slice.py`` -> ``make_slice_meta.py``.
"""

from navis.data.nuscenes_slice.fetch import (
    CAN_BUS_URL,
    PRESETS,
    ArchiveResult,
    extract_with_retries,
    fetch_can_bus,
    missing_files,
    read_file_list,
)
from navis.data.nuscenes_slice.metadata import (
    filter_infos,
    keep_sample_data,
    link_maps,
    load_tables,
    slice_tables,
    write_tables,
)
from navis.data.nuscenes_slice.scenes import (
    SceneStats,
    load_scene_stats,
    load_table,
    official_split,
    select_nested,
    select_scenes,
    slice_metrics,
)

__all__ = [
    "CAN_BUS_URL",
    "PRESETS",
    "ArchiveResult",
    "SceneStats",
    "extract_with_retries",
    "fetch_can_bus",
    "filter_infos",
    "keep_sample_data",
    "link_maps",
    "load_scene_stats",
    "load_table",
    "load_tables",
    "missing_files",
    "official_split",
    "read_file_list",
    "select_nested",
    "select_scenes",
    "slice_metrics",
    "slice_tables",
    "write_tables",
]
