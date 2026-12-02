"""Representative nuScenes slices: pick scenes, fetch only their files, write devkit-loadable metadata.

Pipeline (CLIs in ``scripts/``): ``select_slice.py`` -> ``fetch_slice.py`` -> ``make_slice_meta.py``.
"""

from navis.data.nuscenes_slice.fetch import (
    CAN_BUS_URL,
    PRESETS,
    ArchiveResult,
    extract_with_retries,
    fetch_archives,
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
    write_file_list,
    write_tables,
)
from navis.data.nuscenes_slice.scenes import (
    SceneStats,
    build_slice,
    load_scene_stats,
    load_table,
    official_split,
    scenes_from_slice,
    select_nested,
    select_scenes,
    slice_metrics,
)
from navis.data.nuscenes_slice.shards import (
    done_archives,
    mark_archives_done,
    pack_new_files,
    packed_files,
    restore_shards,
    restore_slice,
    save_slice_metadata,
)

__all__ = [
    "CAN_BUS_URL",
    "PRESETS",
    "ArchiveResult",
    "SceneStats",
    "build_slice",
    "done_archives",
    "extract_with_retries",
    "fetch_archives",
    "fetch_can_bus",
    "filter_infos",
    "keep_sample_data",
    "link_maps",
    "load_scene_stats",
    "load_table",
    "load_tables",
    "mark_archives_done",
    "missing_files",
    "official_split",
    "pack_new_files",
    "packed_files",
    "read_file_list",
    "restore_shards",
    "restore_slice",
    "save_slice_metadata",
    "scenes_from_slice",
    "select_nested",
    "select_scenes",
    "slice_metrics",
    "slice_tables",
    "write_file_list",
    "write_tables",
]
