"""Stream nuScenes archives and keep only listed files; the archives never touch disk.

Disk needed = size of the extracted subset, not the archives. Network transfer is still the full
size of every archive streamed (gzip cannot be seeked). Archives are grouped by sensor folder, not
by scene, so every archive of a preset has to be streamed. Respect the nuScenes terms of use.
"""

from __future__ import annotations

import io
import os
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from collections.abc import Callable, Collection, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import IO, NamedTuple

BASE_URL = "https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0/"
PRESETS: dict[str, list[str]] = {
    # ~45 GB: keyframes of every sensor
    "keyframes": [f"{BASE_URL}v1.0-trainval{i:02d}_keyframes.tgz" for i in range(1, 11)],
    # ~2.2 GB: radar keyframes + sweeps
    "radar": [f"{BASE_URL}v1.0-trainval{i:02d}_blobs_radar.tgz" for i in range(1, 11)],
    # ~135 GB: lidar keyframes + sweeps
    "lidar": [f"{BASE_URL}v1.0-trainval{i:02d}_blobs_lidar.tgz" for i in range(1, 11)],
}
CAN_BUS_URL = BASE_URL + "can_bus.zip"  # ~0.78 GB


def member_path(name: str) -> str | None:
    """Archive member name -> dataset-relative path ('samples/...' or 'sweeps/...')."""
    for tag in ("samples/", "sweeps/"):
        i = name.find(tag)
        if i >= 0:
            return name[i:]
    return None


def read_file_list(path: str, exclude_channels: Collection[str] = ()) -> set[str]:
    """Dataset-relative paths from a file list (one per line), minus excluded channels."""
    wanted = set()
    with open(path) as f:
        for line in f:
            p = line.strip()
            parts = p.split("/")
            if p and not (len(parts) > 1 and parts[1] in exclude_channels):
                wanted.add(p)
    return wanted


def open_source(src: str) -> IO[bytes]:
    """Local path or http(s) URL as a binary stream."""
    if src.startswith(("http://", "https://")):
        req = urllib.request.Request(src, headers={"User-Agent": "nusc-slice-fetch/1.0"})
        return urllib.request.urlopen(req, timeout=120)
    return open(src, "rb")


def shrink_jpeg(data: bytes, size: tuple[int, int], quality: int = 90) -> bytes:
    """Re-encode a JPEG at ``size`` (W, H); DCT-domain draft makes 2x downscales fast and exact."""
    from PIL import Image

    src = Image.open(io.BytesIO(data))
    src.draft("RGB", size)
    im = src.convert("RGB")
    if im.size != size:
        im = im.resize(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _write_atomic(dst: str, data: bytes) -> bool:
    """Write via a per-process temp file + rename. False if another stream wrote ``dst`` first."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    # Per-process name: keyframe and sensor-blob archives share samples/ files and stream in parallel.
    tmp = f"{dst}.{os.getpid()}.part"
    with open(tmp, "wb") as f:
        f.write(data)
    try:
        os.replace(
            tmp, dst
        )  # atomic: a killed run never leaves a truncated file that looks complete
    except OSError:
        if not os.path.exists(dst):
            raise
        os.remove(tmp)  # Windows: another stream just wrote the same (identical) file
        return False
    return True


class ArchiveResult(NamedTuple):
    tag: str
    kept: int  # wanted files from this archive now on disk (new or already present)
    new_bytes: int
    members: int
    seconds: float
    error: str | None


def extract_wanted(
    src: str,
    wanted: Collection[str],
    out: str,
    image_size: tuple[int, int] | None = None,
    quality: int = 90,
    tag: str = "",
) -> tuple[int, int, int]:
    """One streaming pass over a .tgz; returns (kept, new_bytes, members). Existing files are
    skipped, so an interrupted pass can simply be repeated."""
    got = nbytes = seen = 0
    t0 = last = time.time()
    with open_source(src) as raw, tarfile.open(fileobj=raw, mode="r|gz") as tf:
        for m in tf:
            seen += 1
            if time.time() - last > 60:
                last = time.time()
                print(
                    f"[{tag}] {seen:,} members scanned, {got:,} kept, {last - t0:.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
            key = member_path(m.name) if m.isfile() else None
            if key is None or key not in wanted:
                continue
            dst = os.path.join(out, key)
            if os.path.exists(dst):
                got += 1
                continue
            f = tf.extractfile(m)
            assert f is not None
            data = f.read()
            if (
                image_size
                and key.startswith("samples/CAM_")
                and key.lower().endswith((".jpg", ".jpeg"))
            ):
                data = shrink_jpeg(data, image_size, quality)
            if _write_atomic(dst, data):
                got += 1
                nbytes += len(data)
    return got, nbytes, seen


def extract_with_retries(
    src: str,
    wanted: Collection[str],
    out: str,
    image_size: tuple[int, int] | None = None,
    quality: int = 90,
    retries: int = 3,
) -> ArchiveResult:
    """:func:`extract_wanted`, restarted on network drops / truncated gzip (done files are skipped)."""
    tag = os.path.basename(src.split("?")[0])
    for attempt in range(1, retries + 1):
        t0 = time.time()
        try:
            got, nbytes, seen = extract_wanted(src, wanted, out, image_size, quality, tag)
            return ArchiveResult(tag, got, nbytes, seen, time.time() - t0, None)
        except (OSError, EOFError, tarfile.TarError) as e:
            print(f"[{tag}] attempt {attempt}/{retries} failed: {e!r}", file=sys.stderr, flush=True)
            time.sleep(5 * attempt)
    return ArchiveResult(tag, 0, 0, 0, 0.0, "gave up")


def missing_files(wanted: Iterable[str], out: str) -> list[str]:
    return [p for p in sorted(wanted) if not os.path.exists(os.path.join(out, p))]


def fetch_can_bus(scene_names: Iterable[str], out: str, url: str = CAN_BUS_URL) -> int:
    """Download the CAN bus zip to a temp file in ``out`` and extract only ``scene_names``'
    files to ``out/can_bus/``. Returns the number of files extracted."""
    nums = {n.split("-")[-1] for n in scene_names}
    n = 0
    os.makedirs(out, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".zip", dir=out, delete=True) as tmp:
        with open_source(url) as r:
            while chunk := r.read(1 << 20):
                tmp.write(chunk)
        tmp.flush()
        # Pass the open handle: Windows refuses to reopen a NamedTemporaryFile by name.
        with zipfile.ZipFile(tmp) as z:
            for info in z.infolist():
                base = os.path.basename(info.filename)
                if base.startswith("scene-") and base.split("_")[0].split("-")[1] in nums:
                    z.extract(info, out)
                    n += 1
    return n


def fetch_archives(
    archives: Sequence[str],
    wanted: Collection[str],
    out: str,
    workers: int = 4,
    image_size: tuple[int, int] | None = None,
    quality: int = 90,
    retries: int = 3,
    on_result: Callable[[ArchiveResult], None] | None = None,
) -> list[ArchiveResult]:
    """Stream ``archives`` (``workers`` in parallel processes) and keep the ``wanted`` files in ``out``.

    Results come back in ``archives`` order; ``on_result`` is called as each one is collected.
    """
    os.makedirs(out, exist_ok=True)
    results = []
    if workers <= 1 or len(archives) <= 1:  # no process pool needed
        for src in archives:
            r = extract_with_retries(src, wanted, out, image_size, quality, retries)
            if on_result is not None:
                on_result(r)
            results.append(r)
        return results
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(archives)))) as ex:
        futures = [
            ex.submit(extract_with_retries, src, wanted, out, image_size, quality, retries)
            for src in archives
        ]
        for fut in futures:
            r = fut.result()
            if on_result is not None:
                on_result(r)
            results.append(r)
    return results
