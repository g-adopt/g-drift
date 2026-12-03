"""Tests for gdrift.PointObservations."""

import json

import h5py
import numpy as np
import pytest

from gdrift.observations import PointObservations

KIND_NAMES = {0: "oceanic", 1: "continental", 2: "shelf"}


def columns(n=6):
    value = np.linspace(-1000.0, 1500.0, n)
    return dict(
        lon=np.linspace(-170, 170, n), lat=np.linspace(-60, 60, n), value=value,
        lower=value - 200.0, upper=value + 300.0, kind=np.arange(n) % 3,
    )


def write_points(path, cols=None, kind_names=KIND_NAMES, extra=None, **attrs):
    cols = columns() if cols is None else cols
    with h5py.File(path, "w") as f:
        for name, values in {**cols, **(extra or {})}.items():
            f.create_dataset(name, data=values)
        f.attrs["kind_names"] = json.dumps({str(k): v for k, v in kind_names.items()})
        f.attrs["loading"] = attrs.pop("loading", "water")
        f.attrs["datum"] = attrs.pop("datum", "WGS84 ellipsoid")
        f.attrs["units"] = attrs.pop("units", "m")
        for k, v in attrs.items():
            f.attrs[k] = v
    return path


@pytest.fixture
def obs(tmp_path):
    return PointObservations.from_file(write_points(tmp_path / "p.h5", extra={"age": np.arange(6.0) * 10},
                                                    citation="synthetic"))


def test_from_file_and_access(obs):
    cols = columns()
    assert len(obs) == 6
    assert obs.kind_names == KIND_NAMES
    assert (obs.loading, obs.datum, obs.units) == ("water", "WGS84 ellipsoid", "m")
    assert obs.metadata["citation"] == "synthetic"
    for name in ("lon", "lat", "value", "lower", "upper", "kind"):
        np.testing.assert_array_equal(getattr(obs, name), cols[name])
    assert obs.columns == ["lon", "lat", "value", "lower", "upper", "kind", "age"]
    np.testing.assert_array_equal(obs["age"], np.arange(6.0) * 10)
    with pytest.raises(KeyError):
        obs["moho_depth"]


def test_select(obs):
    cases = [
        ("oceanic", [0, 3]), (1, [1, 4]), (np.int64(2), [2, 5]),
        (["oceanic", 2], [0, 2, 3, 5]), (np.array([0, 1]), [0, 1, 3, 4]), (("shelf",), [2, 5]),
    ]
    for kind, expected in cases:
        sel = obs.select(kind=kind)
        assert isinstance(sel, PointObservations)
        np.testing.assert_array_equal(sel.value, obs.value[expected])
        np.testing.assert_array_equal(sel["age"], obs["age"][expected])
        assert sel.kind_names == obs.kind_names and sel.loading == obs.loading
    for kind, match in (("glacier", "Unknown kind"), (7, "Unknown kind"), (1.7, "name or an integer"),
                        (True, "name or an integer"), ("1", "Unknown kind")):
        with pytest.raises(ValueError, match=match):
            obs.select(kind=kind)


def _with(**changes):
    cols = columns()
    for name, (index, value) in changes.items():
        cols[name] = cols[name].astype(float) if name != "kind" else cols[name]
        cols[name][index] = value
    return cols


@pytest.mark.parametrize("kwargs, match", [
    ({"cols": _with(upper=(2, -1e9))}, "lower <= value <= upper"),
    ({"cols": _with(lat=(1, 95.0))}, "Latitude must be in"),
    ({"cols": _with(lon=(0, np.nan))}, "must be finite"),
    ({"loading": "ice"}, "loading"),
    ({"units": "km"}, "units"),
    ({"kind_names": {0: "oceanic", 1: "continental"}}, "no name"),
    ({"kind_names": {0: "oceanic", 1: "oceanic", 2: "shelf"}}, "same name"),
    ({"extra": {"age": np.zeros(5)}}, "'age' has shape"),
    ({"cols": {k: v for k, v in columns().items() if k != "lower"}}, "missing"),
], ids=["bounds", "latitude", "longitude_nan", "loading", "units", "kind_without_name", "duplicate_kind_names",
        "extra_length", "missing_column"])
def test_invalid_files(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        PointObservations.from_file(write_points(tmp_path / "p.h5", **kwargs))
