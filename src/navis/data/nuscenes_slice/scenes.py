"""Per-scene statistics and stratified, class-aware selection of a representative nuScenes slice.

Selection is scene-level: keyframes inside a 20 s scene are ~2 Hz and highly correlated, so diversity
lives in scenes (location x lighting/weather x class mix), not frames. Whole scenes are kept so
temporal models (BEVFormer, ViDAR) still get contiguous history. Only the metadata JSON
(``v1.0-trainval_meta``) is needed, not the sensor blobs.
"""

from __future__ import annotations

import json
import math
import os
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from navis.data.nuscenes import NUSCENES_DETECTION_CLASSES, detection_class

Row = dict[str, Any]


def load_table(dataroot: str, version: str, table: str) -> list[Row]:
    """One nuScenes metadata table, e.g. ``load_table(root, "v1.0-trainval", "scene")``."""
    with open(os.path.join(dataroot, version, table + ".json")) as f:
        return json.load(f)


def scene_condition(description: str) -> str:
    """'night', 'rain' or 'day' from a scene description (night wins over rain).

    Substring matching is exact on v1.0-trainval: 'rain' (165 scenes) and 'night' (99) never occur
    inside other words there.
    """
    d = description.lower()
    return "night" if "night" in d else ("rain" if "rain" in d else "day")


@dataclass
class SceneStats:
    name: str
    token: str
    log: str
    location: str
    condition: str  # 'day' | 'night' | 'rain'
    num_samples: int
    annotations: Counter[str] = field(default_factory=Counter)  # boxes per detection class
    instances: Counter[str] = field(default_factory=Counter)  # distinct objects per detection class

    @property
    def stratum(self) -> tuple[str, str]:
        return (self.location, self.condition)


def load_scene_stats(dataroot: str, version: str = "v1.0-trainval") -> dict[str, SceneStats]:
    """``{scene name: SceneStats}`` computed from the metadata tables only."""
    log_loc = {lg["token"]: lg["location"] for lg in load_table(dataroot, version, "log")}
    cat_cls = {
        c["token"]: detection_class(c["name"]) for c in load_table(dataroot, version, "category")
    }
    inst_cls = {
        i["token"]: cat_cls.get(i["category_token"])
        for i in load_table(dataroot, version, "instance")
    }
    smp_scene = {s["token"]: s["scene_token"] for s in load_table(dataroot, version, "sample")}

    ann_cnt: dict[str, Counter[str]] = defaultdict(Counter)
    inst_scene: dict[str, str] = {}
    for a in load_table(dataroot, version, "sample_annotation"):
        cls = inst_cls.get(a["instance_token"])
        if cls is None:
            continue
        sc = smp_scene[a["sample_token"]]
        ann_cnt[sc][cls] += 1
        inst_scene[a["instance_token"]] = sc
    inst_cnt: dict[str, Counter[str]] = defaultdict(Counter)
    for it, sc in inst_scene.items():
        inst_cnt[sc][inst_cls[it]] += 1  # type: ignore[index]

    return {
        s["name"]: SceneStats(
            name=s["name"],
            token=s["token"],
            log=s["log_token"],
            location=log_loc[s["log_token"]],
            condition=scene_condition(s.get("description", "")),
            num_samples=s["nbr_samples"],
            annotations=ann_cnt[s["token"]],
            instances=inst_cnt[s["token"]],
        )
        for s in load_table(dataroot, version, "scene")
    }


def official_split(split_file: str | None = None) -> dict[str, list[str]]:
    """Scene names per split: from a JSON file, else the devkit's official split."""
    if split_file:
        with open(split_file) as f:
            return json.load(f)
    from nuscenes.utils.splits import create_splits_scenes  # pip install nuscenes-devkit

    return create_splits_scenes()


# --------------------------------------------------------------------------------------- selection
def stratum_quotas(
    strata: dict[tuple[str, str], list[SceneStats]], n: int, boost: float = 1.0, floor: int = 2
) -> dict[tuple[str, str], int]:
    """Proportional (D'Hondt) seats per (location, condition) stratum, at least ``floor`` each.

    ``boost > 1`` over-weights night/rain strata for robustness.
    """
    w = {k: len(v) * (boost if k[1] != "day" else 1.0) for k, v in strata.items()}
    q = {k: min(len(v), floor) for k, v in strata.items()}
    while sum(q.values()) > n:  # floors alone exceed the budget (tiny n)
        k = max(q, key=lambda k: q[k])
        q[k] -= 1
    while sum(q.values()) < n:
        open_ = [k for k in strata if q[k] < len(strata[k])]
        if not open_:
            break
        k = max(open_, key=lambda k: w[k] / (q[k] + 1))
        q[k] += 1
    return q


def select_scenes(
    pool: Sequence[SceneStats],
    n: int,
    boost: float = 1.0,
    floor: int = 2,
    rare_boost: float = 1.5,
    log_penalty: float = 0.5,
    seed: int = 0,
    class_greedy: bool = True,
) -> list[SceneStats]:
    """Pick ``n`` scenes: stratum quotas, then greedy coverage of per-class annotation targets.

    Targets are each class's pool share scaled to ``n`` (x ``rare_boost`` for the 3 rarest classes);
    scenes from an already used log are down-weighted by ``log_penalty`` (one log = one drive).
    Deterministic for a given ``seed`` and pool order.

    Known trade-off: early greedy picks favour crowded scenes, so the slice has more objects per
    frame than the pool (``ann_per_sample_ratio`` ~1.3-1.5 on v1.0-trainval) in exchange for more
    distinct objects of the rarest classes.

    ``class_greedy=False`` keeps the stratum quotas and the log penalty but picks at random inside the
    quotas: an unbiased stratified sample, the right choice for validation scenes.
    """
    rng = random.Random(seed)
    n = min(n, len(pool))
    strata: dict[tuple[str, str], list[SceneStats]] = defaultdict(list)
    for s in pool:
        strata[s.stratum].append(s)
    remaining = stratum_quotas(strata, n, boost, floor)

    tot: Counter[str] = Counter()
    for s in pool:
        tot.update(s.annotations)
    classes = NUSCENES_DETECTION_CLASSES
    rare = set(sorted(classes, key=lambda c: tot[c])[:3])
    frac = n / len(pool)
    target = {c: min(tot[c], frac * tot[c] * (rare_boost if c in rare else 1.0)) for c in classes}

    cur: Counter[str] = Counter()
    chosen: list[SceneStats] = []
    used_logs: Counter[str] = Counter()
    left = {s.name for s in pool}
    while len(chosen) < n:
        best, best_score = None, -1.0
        # Iterate in pool order, never over the set: str hashing is randomized per process, and the
        # tie-break noise below is drawn in iteration order, so set order would make `seed` useless.
        for s in pool:
            if s.name not in left or remaining[s.stratum] <= 0:
                continue
            penalty = log_penalty if used_logs[s.log] else 1.0
            if not class_greedy:
                score = rng.random() * penalty
            else:
                gain = 0.0
                for c in classes:
                    t = target[c]
                    if t > 0:
                        gain += min(1.0, (cur[c] + s.annotations[c]) / t) - min(1.0, cur[c] / t)
                score = gain * penalty + rng.random() * 1e-6
            if score > best_score:
                best, best_score = s, score
        if best is None:
            break
        chosen.append(best)
        left.discard(best.name)
        cur.update(best.annotations)
        used_logs[best.log] += 1
        remaining[best.stratum] -= 1
    return chosen


def select_nested(
    pool: Sequence[SceneStats], sizes: Iterable[int], boost: float = 1.0, seed: int = 0
) -> dict[int, list[SceneStats]]:
    """Slices where each smaller one is a stratified subset of the next larger one, so a study can
    escalate 50 -> 100 -> 200 scenes without fetching data again. ``boost`` applies to the largest."""
    order = sorted(sizes, reverse=True)
    out: dict[int, list[SceneStats]] = {}
    cur: Sequence[SceneStats] = pool
    for n in order:
        cur = select_scenes(cur, n, boost if n == order[0] else 1.0, seed=seed)
        out[n] = cur
    return out


# ----------------------------------------------------------------------------------------- metrics
def _jsd(p: dict[Any, float], q: dict[Any, float]) -> float:
    ks = set(p) | set(q)
    m = {k: 0.5 * (p.get(k, 0) + q.get(k, 0)) for k in ks}

    def kl(a: dict[Any, float]) -> float:
        return sum(a[k] * math.log2(a[k] / m[k]) for k in ks if a.get(k, 0) > 0)

    return 0.5 * kl(p) + 0.5 * kl(q)


def _normalize(c: Counter[Any]) -> dict[Any, float]:
    t = sum(c.values())
    return {k: v / t for k, v in c.items()}


def _class_dist(scenes: Sequence[SceneStats]) -> dict[str, float]:
    c: Counter[str] = Counter()
    for s in scenes:
        c.update(s.annotations)
    return _normalize(c)


def _ann_per_sample(scenes: Sequence[SceneStats]) -> float:
    boxes = sum(sum(s.annotations.values()) for s in scenes)
    return boxes / max(1, sum(s.num_samples for s in scenes))


def slice_metrics(pool: Sequence[SceneStats], sel: Sequence[SceneStats]) -> dict[str, Any]:
    """How well ``sel`` represents ``pool``.

    strata_tv: total-variation distance of the (location, condition) mix; class_jsd: Jensen-Shannon
    divergence of the box class mix; ann_per_sample_ratio: object density vs pool (>1 = crowded
    scenes over-represented); min_class_instances: distinct objects of the rarest class.
    """
    p = _normalize(Counter(s.stratum for s in pool))
    q = _normalize(Counter(s.stratum for s in sel))
    inst: Counter[str] = Counter()
    for s in sel:
        inst.update(s.instances)
    classes = NUSCENES_DETECTION_CLASSES
    return {
        "scenes": len(sel),
        "samples": sum(s.num_samples for s in sel),
        "strata_tv": round(0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in set(p) | set(q)), 4),
        "class_jsd": round(_jsd(_class_dist(pool), _class_dist(sel)), 5),
        "ann_per_sample_ratio": round(_ann_per_sample(sel) / _ann_per_sample(pool), 3),
        "min_class_instances": min((inst[c] for c in classes), default=0),
        "rarest_class": min(classes, key=lambda c: inst[c]),
        "logs": len({s.log for s in sel}),
        "frac_of_pool": round(len(sel) / len(pool), 3),
    }


def scenes_from_slice(
    slice_json: str, split: str = "train", tier: int | str | None = None
) -> list[str]:
    """Scene names of a ``slice.json`` split; ``tier`` picks a nested train tier (e.g. 100)."""
    with open(slice_json) as f:
        sl = json.load(f)
    if tier is not None:
        if split != "train":
            raise ValueError("tiers exist only for the train split")
        nested = sl.get("nested", {})
        if str(tier) not in nested:
            raise KeyError(f"tier {tier} not in {slice_json} (has {sorted(nested, key=int)})")
        return list(nested[str(tier)])
    return list(sl[f"{split}_scenes"])


def build_slice(
    train_pool: Sequence[SceneStats],
    val_pool: Sequence[SceneStats],
    *,
    n_train: int = 100,
    tiers: Iterable[int] | None = None,
    n_val: int = 30,
    boost: float = 1.0,
    seed: int = 0,
    radar_sweeps: bool = False,
    lidar_sweeps: int = 0,
    val_greedy: bool = False,
) -> dict[str, Any]:
    """The ``slice.json`` content: chosen scenes, tokens, metrics and the sample_data rule.

    ``tiers`` (e.g. ``(200, 100, 50)``) makes nested train tiers; the train split is the largest.
    Val scenes are a stratified random sample unless ``val_greedy`` (see :func:`select_scenes`).
    """
    nested = select_nested(train_pool, tiers, boost, seed) if tiers else {}
    tr = nested[max(nested)] if nested else select_scenes(train_pool, n_train, boost, seed=seed)
    va = select_scenes(val_pool, n_val, 1.0, seed=seed, class_greedy=val_greedy)
    out: dict[str, Any] = {
        "train_scenes": [s.name for s in tr],
        "val_scenes": [s.name for s in va],
        "scene_tokens": {"train": [s.token for s in tr], "val": [s.token for s in va]},
        "report": {"train": slice_metrics(train_pool, tr), "val": slice_metrics(val_pool, va)},
        "strata_train": {
            f"{k[0]}|{k[1]}": v for k, v in sorted(Counter(s.stratum for s in tr).items())
        },
        # read by make_slice_meta.py so the metadata keeps exactly the files in the file list
        "sample_data": {"radar_sweeps": radar_sweeps, "lidar_sweeps": lidar_sweeps},
    }
    if nested:
        out["nested"] = {str(n): [s.name for s in v] for n, v in nested.items()}
        out["report_nested"] = {str(n): slice_metrics(train_pool, v) for n, v in nested.items()}
    return out
