"""Tests for gdrift.PointObservations."""

import json

import h5py
import numpy as np
import pytest

import gdrift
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
    return PointObservations.from_file(write_points(tmp_path / "p.h5", extra={"age": np.arange(6.0) * 10}))


def test_from_file(obs):
    assert len(obs) == 6
    assert obs.kind_names == KIND_NAMES
    assert obs.loading == "water" and obs.datum == "WGS84 ellipsoid" and obs.units == "m"
    np.testing.assert_array_equal(obs.value, columns()["value"])
    np.testing.assert_array_equal(obs.kind, np.arange(6) % 3)
    assert obs.columns == ["lon", "lat", "value", "lower", "upper", "kind", "age"]
    np.testing.assert_array_equal(obs["age"], np.arange(6.0) * 10)


def test_unknown_column(obs):
    with pytest.raises(KeyError):
        obs["moho_depth"]


@pytest.mark.parametrize("kind, expected", [
    ("oceanic", [0, 3]), (1, [1, 4]), (["oceanic", 2], [0, 2, 3, 5]),
])
def test_select(obs, kind, expected):
    sel = obs.select(kind=kind)
    assert isinstance(sel, PointObservations)
    np.testing.assert_array_equal(sel.value, obs.value[expected])
    np.testing.assert_array_equal(sel["age"], obs["age"][expected])
    assert sel.kind_names == obs.kind_names and sel.loading == obs.loading


def test_select_unknown_kind(obs):
    with pytest.raises(ValueError, match="Unknown kind"):
        obs.select(kind="glacier")
    with pytest.raises(ValueError, match="Unknown kind"):
        obs.select(kind=7)


def test_bounds_are_checked(tmp_path):
    cols = columns()
    cols["upper"][2] = cols["value"][2] - 1.0
    with pytest.raises(ValueError, match="lower <= value <= upper"):
        PointObservations.from_file(write_points(tmp_path / "p.h5", cols=cols))


def test_missing_bounds_are_allowed(tmp_path):
    cols = columns()
    cols["lower"][1] = np.nan
    cols["upper"][3] = np.inf
    obs = PointObservations.from_file(write_points(tmp_path / "p.h5", cols=cols))
    assert np.isnan(obs.lower[1])


def test_loading_is_checked(tmp_path):
    with pytest.raises(ValueError, match="loading"):
        PointObservations.from_file(write_points(tmp_path / "p.h5", loading="ice"))


def test_units_are_checked(tmp_path):
    with pytest.raises(ValueError, match="units"):
        PointObservations.from_file(write_points(tmp_path / "p.h5", units="km"))


def test_kind_without_name(tmp_path):
    with pytest.raises(ValueError, match="no name"):
        PointObservations.from_file(write_points(tmp_path / "p.h5", kind_names={0: "oceanic", 1: "continental"}))


def test_extra_column_of_another_length(tmp_path):
    with pytest.raises(ValueError, match="'age' has shape"):
        PointObservations.from_file(write_points(tmp_path / "p.h5", extra={"age": np.zeros(5)}))


def test_missing_column(tmp_path):
    cols = columns()
    del cols["lower"]
    with pytest.raises(ValueError, match="missing"):
        PointObservations.from_file(write_points(tmp_path / "p.h5", cols=cols))


def test_exported():
    assert gdrift.PointObservations is PointObservations
