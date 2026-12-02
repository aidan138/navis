"""nuScenes slice tooling on a tiny synthetic metadata set with the real table layout.

Each scene: 3 samples; LIDAR_TOP at 4 records per keyframe interval (3 sweeps, then the keyframe),
CAM_FRONT keyframes only, RADAR_FRONT keyframes + 1 sweep per interval, sample_data chains per
channel within the scene (first record has prev ""), as in nuScenes.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tarfile
import zipfile
from collections import Counter

import pytest

from navis.data.nuscenes import detection_class
from navis.data.nuscenes_slice import (
    extract_with_retries,
    fetch_can_bus,
    filter_infos,
    keep_sample_data,
    link_maps,
    load_scene_stats,
    load_tables,
    missing_files,
    select_nested,
    select_scenes,
    slice_metrics,
    slice_tables,
    write_tables,
)
from navis.data.nuscenes_slice import fetch as fetch_mod
from navis.data.nuscenes_slice.metadata import TABLES
from navis.data.nuscenes_slice.scenes import stratum_quotas

VERSION = "v1.0-trainval"
LOCS = ["boston-seaport", "singapore-onenorth"]
DESCR = ["Parked cars, peds", "Night, intersection", "Rain, bus stop", "Wait at light"]
CATS = [
    "vehicle.car",
    "human.pedestrian.adult",
    "vehicle.bus.rigid",
    "human.pedestrian.stroller",
    "vehicle.truck",
]


def make_tables(n_scenes: int = 16) -> dict[str, list[dict]]:
    t: dict[str, list[dict]] = {k: [] for k in TABLES}
    t["category"] = [{"token": f"cat{i}", "name": n} for i, n in enumerate(CATS)]
    t["attribute"], t["visibility"] = [{"token": "a0"}], [{"token": "v0"}]
    sensors = {"LIDAR_TOP": "lidar", "CAM_FRONT": "camera", "RADAR_FRONT": "radar"}
    t["sensor"] = [{"token": f"sen_{c}", "channel": c, "modality": m} for c, m in sensors.items()]
    t["calibrated_sensor"] = [
        {
            "token": f"cs_{c}",
            "sensor_token": f"sen_{c}",
            "camera_intrinsic": [[1266.0, 0.0, 816.0], [0.0, 1266.0, 491.0], [0.0, 0.0, 1.0]]
            if c.startswith("CAM")
            else [],
        }
        for c in sensors
    ]
    t["log"] = [{"token": f"log{i}", "location": LOCS[i % 2]} for i in range(n_scenes // 2)]
    t["map"] = [
        {"token": "map0", "log_tokens": [lg["token"] for lg in t["log"]], "filename": "maps/m.png"}
    ]
    ts = 0
    for sc in range(n_scenes):
        s_tok = f"scene{sc}"
        smp = [f"s{sc}_{k}" for k in range(3)]
        t["scene"].append(
            {
                "token": s_tok,
                "name": f"scene-{sc:04d}",
                "log_token": f"log{sc // 2}",
                "description": DESCR[sc % 4],
                "nbr_samples": 3,
                "first_sample_token": smp[0],
                "last_sample_token": smp[-1],
            }
        )
        for k, tok in enumerate(smp):
            t["sample"].append(
                {
                    "token": tok,
                    "scene_token": s_tok,
                    "timestamp": ts + k,
                    "prev": smp[k - 1] if k else "",
                    "next": smp[k + 1] if k < 2 else "",
                }
            )
        for chan, per_kf, folder in (
            ("LIDAR_TOP", 3, "LIDAR_TOP"),
            ("CAM_FRONT", 0, "CAM_FRONT"),
            ("RADAR_FRONT", 1, "RADAR_FRONT"),
        ):
            recs = []
            for k, tok in enumerate(smp):
                for j in range(per_kf):
                    recs.append(
                        (
                            f"sd_{chan}_{sc}_{k}_sw{j}",
                            tok,
                            False,
                            f"sweeps/{folder}/{sc}_{k}_{j}.bin",
                        )
                    )
                ext = "jpg" if chan.startswith("CAM") else "bin"
                recs.append(
                    (f"sd_{chan}_{sc}_{k}_kf", tok, True, f"samples/{folder}/{sc}_{k}.{ext}")
                )
            for i, (tok, sample_tok, kf, fn) in enumerate(recs):
                t["sample_data"].append(
                    {
                        "token": tok,
                        "sample_token": sample_tok,
                        "is_key_frame": kf,
                        "filename": fn,
                        "ego_pose_token": f"ego_{tok}",
                        "calibrated_sensor_token": f"cs_{chan}",
                        "width": 1600 if chan.startswith("CAM") else 0,
                        "height": 900 if chan.startswith("CAM") else 0,
                        "prev": recs[i - 1][0] if i else "",
                        "next": recs[i + 1][0] if i + 1 < len(recs) else "",
                    }
                )
                t["ego_pose"].append({"token": f"ego_{tok}"})
        # objects: every scene has cars; scene sc has (sc % 5) pedestrians, odd scenes a bus, all a stroller
        objs = (
            [("car", 0)] * 4 + [("ped", 1)] * (sc % 5) + [("bus", 2)] * (sc % 2) + [("stroller", 3)]
        )
        for o, (_, cat) in enumerate(objs):
            inst = f"i{sc}_{o}"
            anns = [f"a{sc}_{o}_{k}" for k in range(3)]
            t["instance"].append(
                {
                    "token": inst,
                    "category_token": f"cat{cat}",
                    "nbr_annotations": 3,
                    "first_annotation_token": anns[0],
                    "last_annotation_token": anns[-1],
                }
            )
            for k, a in enumerate(anns):
                t["sample_annotation"].append(
                    {
                        "token": a,
                        "sample_token": smp[k],
                        "instance_token": inst,
                        "prev": anns[k - 1] if k else "",
                        "next": anns[k + 1] if k < 2 else "",
                    }
                )
        ts += 10
    return t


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
