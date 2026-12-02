"""nuScenes slice tooling on a tiny synthetic metadata set with the real table layout
(``fake_nuscenes.make_tables``: 3 samples per scene, 3 LiDAR sweeps and 1 radar sweep per keyframe
interval, CAM_FRONT keyframes only)."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tarfile
import zipfile
from collections import Counter

import numpy as np
import pytest

from navis.data.nuscenes import detection_class
from navis.data.nuscenes_slice import (
    build_slice,
    done_archives,
    extract_with_retries,
    fetch_can_bus,
    filter_infos,
    keep_sample_data,
    link_maps,
    load_scene_stats,
    load_tables,
    mark_archives_done,
    missing_files,
    pack_new_files,
    packed_files,
    restore_shards,
    restore_slice,
    save_slice_metadata,
    scenes_from_slice,
    select_nested,
    select_scenes,
    slice_metrics,
    slice_tables,
    write_file_list,
    write_tables,
)
from navis.data.nuscenes_slice import fetch as fetch_mod
from navis.data.nuscenes_slice.scenes import stratum_quotas

from .fake_nuscenes import VERSION, make_tables


@pytest.fixture
def dataroot(tmp_path):
    write_tables(make_tables(), str(tmp_path), VERSION)
    (tmp_path / "maps").mkdir()
    (tmp_path / "maps" / "m.png").write_bytes(b"png")
    return str(tmp_path)


@pytest.fixture
def pool(dataroot):
    return list(load_scene_stats(dataroot).values())


def test_detection_class():
    assert detection_class("vehicle.bus.rigid") == "bus"
    assert detection_class("human.pedestrian.police_officer") == "pedestrian"
    assert detection_class("human.pedestrian.stroller") is None
    assert detection_class("vehicle.emergency.police") is None


def test_scene_stats(pool):
    s0, s1, s2 = pool[0], pool[1], pool[2]
    assert (s0.condition, s1.condition, s2.condition) == ("day", "night", "rain")
    assert (s1.location, pool[2].location) == ("boston-seaport", "singapore-onenorth")
    assert s1.annotations == Counter(
        car=12, pedestrian=3, bus=3
    )  # stroller is not a detection class
    assert s1.instances == Counter(car=4, pedestrian=1, bus=1)


def test_quotas_sum_and_floor(pool):
    strata: dict = {}
    for s in pool:
        strata.setdefault(s.stratum, []).append(s)
    for n in (2, 6, 10, 16):
        q = stratum_quotas(strata, n)
        assert sum(q.values()) == n
        assert all(0 <= q[k] <= len(v) for k, v in strata.items())
    assert min(stratum_quotas(strata, 10).values()) >= 1


def test_select_metrics_and_nested(pool):
    sel = select_scenes(pool, 8)
    assert len({s.name for s in sel}) == 8
    m = slice_metrics(pool, sel)
    assert m["scenes"] == 8 and m["samples"] == 24 and m["frac_of_pool"] == 0.5
    nested = select_nested(pool, [4, 8, 12])
    assert (
        {s.name for s in nested[4]} <= {s.name for s in nested[8]} <= {s.name for s in nested[12]}
    )


def test_selection_independent_of_hash_seed(dataroot):
    code = (
        "import sys; from navis.data.nuscenes_slice import load_scene_stats, select_scenes;"
        "p=list(load_scene_stats(sys.argv[1]).values()); print([s.name for s in select_scenes(p, 7, seed=3)])"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code, dataroot],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": h},
        ).stdout
        for h in ("1", "2", "3")
    }
    assert len(outs) == 1


def test_keep_sample_data_lidar_sweeps():
    t = make_tables(2)
    smp = {s["token"]: s["scene_token"] for s in t["sample"]}
    rows = keep_sample_data(t["sample_data"], smp, {"scene0"}, radar_sweeps=False, lidar_sweeps=2)
    names = {r["token"] for r in rows}
    assert "sd_LIDAR_TOP_0_1_sw2" in names and "sd_LIDAR_TOP_0_1_sw1" in names
    assert "sd_LIDAR_TOP_0_1_sw0" not in names  # 3rd sweep back
    assert not any(r["token"].startswith("sd_RADAR_FRONT") and not r["is_key_frame"] for r in rows)
    assert all(smp[r["sample_token"]] == "scene0" for r in rows)
    with_radar = keep_sample_data(t["sample_data"], smp, {"scene0"}, radar_sweeps=True)
    assert (
        sum(not r["is_key_frame"] for r in with_radar) == 3
    )  # 1 radar sweep per keyframe, no lidar


def test_slice_tables_links_and_intrinsics():
    names = {"scene-0001", "scene-0002"}
    out = slice_tables(
        make_tables(), names, radar_sweeps=True, lidar_sweeps=2, image_size=(800, 450)
    )
    assert {s["name"] for s in out["scene"]} == names
    sd = {r["token"]: r for r in out["sample_data"]}
    for r in sd.values():  # every link resolves inside the slice
        assert r["prev"] in sd or r["prev"] == ""
        assert r["next"] in sd or r["next"] == ""
    # upstream create_data walks prev from each LIDAR keyframe: exactly the 2 previous sweeps
    for r in sd.values():
        if r["is_key_frame"] and r["filename"].startswith("samples/LIDAR_TOP"):
            n, cur = 0, r
            while cur["prev"]:
                cur, n = sd[cur["prev"]], n + 1
            assert n == 2
    samples = {s["token"] for s in out["sample"]}
    assert all(a["sample_token"] in samples for a in out["sample_annotation"])
    assert {a["instance_token"] for a in out["sample_annotation"]} == {
        i["token"] for i in out["instance"]
    }
    cam = next(c for c in out["calibrated_sensor"] if c["camera_intrinsic"])
    assert cam["camera_intrinsic"] == [[633.0, 0.0, 408.0], [0.0, 633.0, 245.5], [0.0, 0.0, 1.0]]
    assert {(r["width"], r["height"]) for r in sd.values() if "CAM" in r["filename"]} == {
        (800, 450)
    }
    with pytest.raises(KeyError):
        slice_tables(make_tables(), {"scene-9999"})


def test_written_slice_loads_in_devkit(dataroot, tmp_path):
    pytest.importorskip("nuscenes")
    from nuscenes.nuscenes import NuScenes

    out_root = str(tmp_path / "slice")
    write_tables(
        slice_tables(load_tables(dataroot), {"scene-0003", "scene-0004"}, lidar_sweeps=2), out_root
    )
    assert link_maps(dataroot, out_root) in ("symlinked", "copied")
    nusc = NuScenes(version=VERSION, dataroot=out_root, verbose=False)
    assert len(nusc.scene) == 2 and len(nusc.sample) == 6


def test_filter_infos():
    infos = [{"scene_token": t} for t in ("a", "b", "a", "c")]
    assert len(filter_infos(infos, {"a"})) == 2
    d = filter_infos({"infos": infos, "metadata": {"version": "x"}}, {"b", "c"})
    assert len(d["infos"]) == 2 and d["metadata"] == {"version": "x"}


def _tgz(path, files):
    with tarfile.open(path, "w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def test_extract_resume_and_truncation(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_mod.time, "sleep", lambda s: None)
    files = {f"./samples/RADAR_FRONT/{i}.bin": os.urandom(20_000) for i in range(30)}
    arch = str(tmp_path / "a.tgz")
    _tgz(arch, files)
    wanted = {f"samples/RADAR_FRONT/{i}.bin" for i in range(0, 30, 2)}
    out = str(tmp_path / "out")
    r = extract_with_retries(arch, wanted, out, retries=1)
    assert (r.kept, r.error) == (15, None) and not missing_files(wanted, out)
    assert extract_with_retries(arch, wanted, out, retries=1).new_bytes == 0  # resume
    trunc = str(tmp_path / "t.tgz")
    with open(arch, "rb") as f, open(trunc, "wb") as g:
        g.write(f.read(os.path.getsize(arch) // 2))
    out2 = str(tmp_path / "out2")
    r = extract_with_retries(trunc, wanted, out2, retries=2)
    assert r.error == "gave up"
    got = [os.path.join(d, f) for d, _, fs in os.walk(out2) for f in fs]
    assert got and not any(p.endswith(".part") for p in got)
    for p in got:  # whatever was extracted before the cut is complete
        rel = os.path.relpath(p, out2).replace(os.sep, "/")
        with open(p, "rb") as f:
            assert f.read() == files["./" + rel]


def test_fetch_can_bus(tmp_path):
    z = str(tmp_path / "can_bus.zip")
    with zipfile.ZipFile(z, "w") as zf:
        for n in ("scene-0001", "scene-0002", "scene-0100"):
            zf.writestr(f"can_bus/{n}_pose.json", "{}")
    out = str(tmp_path / "out")
    assert fetch_can_bus(["scene-0001", "scene-0100"], out, z) == 2
    assert sorted(os.listdir(os.path.join(out, "can_bus"))) == [
        "scene-0001_pose.json",
        "scene-0100_pose.json",
    ]
    assert os.listdir(out) == ["can_bus"]  # temp zip removed


def test_random_stratified_selection(pool):
    greedy = select_scenes(pool, 8, seed=1)
    rand = select_scenes(pool, 8, seed=1, class_greedy=False)
    assert len({s.name for s in rand}) == 8
    # same stratum quotas either way
    assert Counter(s.stratum for s in rand) == Counter(s.stratum for s in greedy)
    assert [s.name for s in rand] == [
        s.name for s in select_scenes(pool, 8, seed=1, class_greedy=False)
    ]
    assert {s.name for s in rand} != {
        s.name for s in select_scenes(pool, 8, seed=2, class_greedy=False)
    }


def test_scenes_from_slice(tmp_path):
    p = tmp_path / "slice.json"
    p.write_text(
        '{"train_scenes": ["a", "b", "c"], "val_scenes": ["v"], "nested": {"2": ["a", "b"], "3": ["a", "b", "c"]}}'
    )
    assert scenes_from_slice(str(p)) == ["a", "b", "c"]
    assert scenes_from_slice(str(p), "val") == ["v"]
    assert scenes_from_slice(str(p), tier=2) == ["a", "b"]
    with pytest.raises(KeyError):
        scenes_from_slice(str(p), tier=50)
    with pytest.raises(ValueError):
        scenes_from_slice(str(p), "val", tier=2)


def test_shards_pack_restore_resume(tmp_path):
    root, shards = tmp_path / "local", str(tmp_path / "drive")
    for rel in ("samples/CAM_FRONT/a.jpg", "sweeps/LIDAR_TOP/b.bin"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(rel.encode())
    (root / "samples/CAM_FRONT/c.jpg.123.part").write_bytes(b"partial")
    first = pack_new_files(str(root), shards)
    assert first and first.endswith("0000.tar")
    assert packed_files(shards) == {"samples/CAM_FRONT/a.jpg", "sweeps/LIDAR_TOP/b.bin"}
    assert pack_new_files(str(root), shards) is None  # nothing new
    (root / "samples/LIDAR_TOP").mkdir()
    (root / "samples/LIDAR_TOP/d.bin").write_bytes(b"d")
    assert pack_new_files(str(root), shards).endswith("0001.tar")
    mark_archives_done(shards, ["x.tgz"])
    mark_archives_done(shards, ["y.tgz"])
    assert done_archives(shards) == {"x.tgz", "y.tgz"}
    # an interrupted shard (no .files yet) is ignored
    (tmp_path / "drive" / "0002.tar").write_bytes(b"garbage")
    fresh = tmp_path / "new_runtime"
    assert restore_shards(shards, str(fresh)) == 3
    assert (fresh / "sweeps/LIDAR_TOP/b.bin").read_bytes() == b"sweeps/LIDAR_TOP/b.bin"
    assert restore_shards(shards, str(fresh)) == 0  # existing files are skipped


def test_build_slice_and_file_list(dataroot, pool, tmp_path):
    train, val = pool[:12], pool[12:]
    sl = build_slice(train, val, tiers=(8, 4), n_val=2, radar_sweeps=True, lidar_sweeps=2)
    assert len(sl["train_scenes"]) == 8 and set(sl["nested"]["4"]) <= set(sl["train_scenes"])
    assert len(sl["val_scenes"]) == 2 and sl["sample_data"] == {
        "radar_sweeps": True,
        "lidar_sweeps": 2,
    }
    n, n_key = write_file_list(dataroot, VERSION, sl, str(tmp_path / "files.txt"))
    # per scene: 3 keyframes x 3 channels, 3 radar sweeps, 2 lidar sweeps x 3 keyframes
    assert (n, n_key) == (10 * (9 + 3 + 6), 10 * 9)


def test_slice_round_trip_through_drive(dataroot, tmp_path):
    local, drive = tmp_path / "local", tmp_path / "drive"
    write_tables(slice_tables(load_tables(dataroot), {"scene-0001"}), str(local))
    (local / "slice.json").write_text("{}")
    (local / "samples/CAM_FRONT").mkdir(parents=True)
    (local / "samples/CAM_FRONT/x.jpg").write_bytes(b"x")
    (local / "can_bus").mkdir()
    (local / "can_bus/scene-0001_pose.json").write_text("[]")
    save_slice_metadata(str(local), str(drive))
    pack_new_files(str(local), str(drive / "shards"))
    fresh = tmp_path / "fresh"
    assert restore_slice(str(drive), str(fresh)) == 2
    assert (fresh / VERSION / "scene.json").exists() and (fresh / "slice.json").exists()
    assert (fresh / "can_bus/scene-0001_pose.json").read_text() == "[]"
    assert restore_slice(str(drive), str(fresh)) == 0


def test_eda_scene_motion_and_usage(tmp_path):
    from navis.data.nuscenes_slice.eda import channel_usage, scene_motion

    from .fake_nuscenes import SPEED, YAW_RATE, write_fake_nuscenes

    write_fake_nuscenes(str(tmp_path), n_scenes=2, samples=4)
    motion = scene_motion(str(tmp_path))
    m = motion["scene-0001"]
    assert m.xy.shape == (4, 2) and m.location == "boston-seaport"
    # chord of a circular arc: slightly below the speed
    assert np.allclose(m.speed, SPEED, rtol=1e-2) and np.allclose(m.yaw_rate, YAW_RATE, rtol=1e-6)
    assert m.stationary_frac == 0.0
    usage = channel_usage(str(tmp_path))
    assert usage["samples/CAM_FRONT"][0] == 8 and usage["sweeps/LIDAR_TOP"][0] == 2 * 3 * 3
