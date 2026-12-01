"""Typed dict -> dataclass loading used for YAML model configs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pytest

from navis.utils.dataclass_config import ConfigError, from_dict, to_dict


@dataclass
class Inner:
    mode: Literal["a", "b"] = "a"
    sizes: tuple[int, ...] = (1, 2)
    pair: tuple[int, float] = (1, 2.0)


@dataclass
class Outer:
    rate: float = 0.5
    count: int = 3
    flag: bool = True
    limit: int | None = None
    choice: Literal["x", "y"] | None = "x"
    inner: Inner = field(default_factory=Inner)

    def __post_init__(self) -> None:
        if self.count < 0:
            raise ValueError("count must be >= 0")


def test_round_trip_and_defaults() -> None:
    cfg = from_dict(Outer, {"rate": 1, "inner": {"sizes": [4, 5, 6], "pair": [3, 4]}})
    assert cfg == Outer(rate=1.0, inner=Inner(sizes=(4, 5, 6), pair=(3, 4.0)))
    assert isinstance(cfg.rate, float) and isinstance(cfg.inner.sizes, tuple)
    assert from_dict(Outer, to_dict(cfg)) == cfg
    assert from_dict(Outer, {}) == Outer()


def test_optional_and_literal() -> None:
    assert from_dict(Outer, {"limit": None, "choice": None}).choice is None
    assert from_dict(Outer, {"limit": 7, "choice": "y"}).limit == 7


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"rat": 1.0}, "unknown key"),
        ({"inner": {"mod": "a"}}, r"inner: unknown key"),
        ({"count": 1.5}, "count: expected int"),
        ({"flag": 1}, "flag: expected bool"),
        ({"count": True}, "count: expected int"),
        ({"inner": {"mode": "c"}}, r"inner.mode: 'c' is not one of"),
        ({"inner": {"sizes": "123"}}, r"inner.sizes: expected a list"),
        ({"inner": {"pair": [1]}}, r"inner.pair: expected 2 items"),
        ({"inner": {"sizes": [1, "x"]}}, r"inner.sizes\[1\]"),
        ({"inner": 3}, "inner: expected a mapping"),
        ({"count": -1}, "count must be >= 0"),
    ],
)
def test_errors_name_the_key(data: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        from_dict(Outer, data)
