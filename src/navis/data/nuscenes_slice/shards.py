"""Keep a fetched slice on slow, persistent storage (e.g. Google Drive) as a few large tar shards.

Drive's FUSE mount handles hundreds of thousands of small files very slowly, and Colab's local disk
is lost on a runtime reset. So data is fetched to local disk, each batch of new files is appended as
one tar shard in ``shard_dir``, and a new runtime restores the shards to local disk before resuming.

A slice on Drive: ``slice.json``, ``files.txt``, ``<version>/`` tables and ``maps/`` as plain files
(:func:`save_slice_metadata`), sensor data and CAN bus in ``shards/`` (:func:`restore_slice`).

Layout of ``shard_dir``: ``NNNN.tar`` + ``NNNN.files`` (member list; written last, so a shard without
it is incomplete and ignored) and ``archives_done.json`` (source archives whose files are all packed).
"""

from __future__ import annotations

import json
import os
import shutil
import tarfile
from collections.abc import Iterable

DATA_DIRS = ("samples", "sweeps", "can_bus")
_DONE = "archives_done.json"


def _shards(shard_dir: str) -> list[str]:
    """Names (without extension) of complete shards, in order."""
    if not os.path.isdir(shard_dir):
        return []
    return sorted(f[: -len(".files")] for f in os.listdir(shard_dir) if f.endswith(".files"))


def packed_files(shard_dir: str) -> set[str]:
    """Dataset-relative paths already stored in complete shards."""
    out: set[str] = set()
    for name in _shards(shard_dir):
        with open(os.path.join(shard_dir, name + ".files")) as f:
            out.update(line.strip() for line in f if line.strip())
    return out


def _local_files(root: str, dirs: Iterable[str]) -> list[str]:
    files = []
    for d in dirs:
        for dp, _, fns in os.walk(os.path.join(root, d)):
            for fn in fns:
                if not fn.endswith(".part"):
                    files.append(os.path.relpath(os.path.join(dp, fn), root).replace(os.sep, "/"))
    return sorted(files)


def pack_new_files(root: str, shard_dir: str, dirs: Iterable[str] = DATA_DIRS) -> str | None:
    """Tar every file under ``root/<dirs>`` that no complete shard holds yet into a new shard.

    Returns the shard path, or ``None`` if there was nothing new.
    """
    new = sorted(set(_local_files(root, dirs)) - packed_files(shard_dir))
    if not new:
        return None
    os.makedirs(shard_dir, exist_ok=True)
    existing = [int(n) for n in _shards(shard_dir) if n.isdigit()]
    name = f"{max(existing, default=-1) + 1:04d}"
    tar_path = os.path.join(shard_dir, name + ".tar")
    with tarfile.open(tar_path + ".part", "w") as tf:
        for rel in new:
            tf.add(os.path.join(root, rel), arcname=rel, recursive=False)
    os.replace(tar_path + ".part", tar_path)
    with open(os.path.join(shard_dir, name + ".files.part"), "w") as f:
        f.writelines(rel + "\n" for rel in new)
    os.replace(
        os.path.join(shard_dir, name + ".files.part"), os.path.join(shard_dir, name + ".files")
    )
    return tar_path


def restore_shards(shard_dir: str, root: str) -> int:
    """Extract every complete shard into ``root``, skipping files that already exist there.

    Returns the number of files written.
    """
    n = 0
    for name in _shards(shard_dir):
        with tarfile.open(os.path.join(shard_dir, name + ".tar")) as tf:
            for m in tf:
                if not m.isfile() or os.path.exists(os.path.join(root, m.name)):
                    continue
                tf.extract(m, root, filter="data")  # rejects absolute paths and '..'
                n += 1
    return n


def done_archives(shard_dir: str) -> set[str]:
    path = os.path.join(shard_dir, _DONE)
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return set(json.load(f))


def mark_archives_done(shard_dir: str, archives: Iterable[str]) -> None:
    """Record archives whose wanted files are all packed (call after :func:`pack_new_files`)."""
    os.makedirs(shard_dir, exist_ok=True)
    done = sorted(done_archives(shard_dir) | set(archives))
    path = os.path.join(shard_dir, _DONE)
    with open(path + ".part", "w") as f:
        json.dump(done, f, indent=1)
    os.replace(path + ".part", path)


SLICE_FILES = ("slice.json", "files.txt")


def save_slice_metadata(local_root: str, drive_root: str, version: str = "v1.0-trainval") -> None:
    """Copy the small, non-sharded parts of a slice (tables, maps, slice.json, file list) to Drive."""
    os.makedirs(drive_root, exist_ok=True)
    for d in (version, "maps"):
        src = os.path.join(local_root, d)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(drive_root, d), dirs_exist_ok=True)
    for f in SLICE_FILES:
        if os.path.exists(os.path.join(local_root, f)):
            shutil.copy2(os.path.join(local_root, f), os.path.join(drive_root, f))


def restore_slice(drive_root: str, local_root: str, version: str = "v1.0-trainval") -> int:
    """Rebuild a working copy on fast local disk: metadata files, then every complete shard.

    Returns the number of data files extracted (0 when the copy is already complete).
    """
    os.makedirs(local_root, exist_ok=True)
    for d in (version, "maps"):
        src = os.path.join(drive_root, d)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(local_root, d), dirs_exist_ok=True)
    for f in SLICE_FILES:
        if os.path.exists(os.path.join(drive_root, f)):
            shutil.copy2(os.path.join(drive_root, f), os.path.join(local_root, f))
    return restore_shards(os.path.join(drive_root, "shards"), local_root)
