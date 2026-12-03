"""Tests for gdrift.load, the layout table, and the array attributes of load_dataset."""

import h5py
import numpy as np
import pytest

import gdrift
from gdrift import io as gio
from gdrift import loader
from gdrift.datasetnames import DATASET_REGISTRY, Dataset, DatasetRegistry, DatasetType, UtilityClass


def fibonacci(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z**2)
    phi = np.pi * (1 + 5**0.5) * i
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


@pytest.fixture
def grid_file(tmp_path):
    path = tmp_path / "grid.h5"
    unit = fibonacci(500)
    with h5py.File(path, "w") as f:
        f.create_dataset("coordinates", data=unit)
        f.create_dataset("age", data=unit[:, 2]).attrs["units"] = "Myr"
        f.attrs["citation"] = "synthetic"
    return path


def fake_dataset(name, layout, utility):
    return Dataset(name=name, dataset_type=DatasetType.SURFACE_FIELD, source="synthetic",
                   utility=utility, layout=layout)


@pytest.fixture
def fake_registry(monkeypatch, grid_file):
    registry = DatasetRegistry([
        fake_dataset("2d_test_grid", "fibonacci_grid", UtilityClass.FIBONACCI_GRID),
        fake_dataset("2d_test_nolayout", None, None),
    ])
    monkeypatch.setattr(loader, "DATASET_REGISTRY", registry)
    monkeypatch.setattr(loader, "fetch_dataset", lambda name: grid_file)
    return registry


def test_load_by_layout(fake_registry):
    grid = gdrift.load("2d_test_grid")
    assert isinstance(grid, gdrift.FibonacciGrid)
    assert grid.labels == ["age"] and grid.units("age") == "Myr"


@pytest.mark.parametrize("name", ["2d_test_nolayout", "no_such_dataset"])
def test_load_refuses_other_datasets(fake_registry, name):
    with pytest.raises(ValueError, match="fibonacci_grid, spherical_harmonics, points"):
        gdrift.load(name)


def test_manifest_layouts_match_utilities():
    """Each manifest entry with a layout has the utility class of its layout."""
    assert loader.layout_problems(DATASET_REGISTRY.list_datasets()) == []


def test_layout_check_on_a_fake_registry():
    good = [fake_dataset(f"ds_{layout}", layout, UtilityClass(cls.__name__))
            for layout, cls in loader.LAYOUT_CLASSES.items()]
    assert loader.layout_problems(good) == []
    bad = [
        fake_dataset("wrong_utility", "points", UtilityClass.FIBONACCI_GRID),
        fake_dataset("no_utility", "spherical_harmonics", None),
        fake_dataset("unknown_layout", "latlon_grid", UtilityClass.FIBONACCI_GRID),
    ]
    problems = loader.layout_problems(bad)
    assert len(problems) == 3
    assert "POINT_OBSERVATIONS" in problems[0] and "SPHERICAL_HARMONICS" in problems[1]
    assert "unknown layout" in problems[2]


def test_layout_is_read_from_the_manifest(monkeypatch):
    from gdrift import datasetnames
    manifest = {"datasets": [{"name": "2d_x", "type": "SURFACE_FIELD", "source": "synthetic",
                              "utility": "FIBONACCI_GRID", "layout": "fibonacci_grid"}]}
    monkeypatch.setattr(datasetnames, "_load_manifest", lambda: manifest)
    (ds,) = datasetnames._build_registry_from_manifest()
    assert ds.layout == "fibonacci_grid" and ds.utility == UtilityClass.FIBONACCI_GRID


# ── load_dataset with the attributes of each array ─────────────────────────

@pytest.fixture
def patched_fetch(monkeypatch, grid_file):
    monkeypatch.setattr(gio, "fetch_dataset", lambda name: grid_file)
    return grid_file


def test_load_dataset_keeps_its_return_values(patched_fetch):
    data = gio.load_dataset("any")
    assert isinstance(data, dict) and set(data) == {"coordinates", "age"}
    data, meta = gio.load_dataset("any", return_metadata=True)
    assert isinstance(data, dict) and meta["citation"] == "synthetic"


def test_load_dataset_returns_array_attributes(patched_fetch):
    data, attrs = gio.load_dataset("any", return_attributes=True)
    assert attrs == {"coordinates": {}, "age": {"units": "Myr"}}
    data, meta, attrs = gio.load_dataset("any", return_metadata=True, return_attributes=True)
    assert meta["citation"] == "synthetic" and attrs["age"]["units"] == "Myr"
    data, attrs = gio.load_dataset("any", table_names=["age"], return_attributes=True)
    assert set(data) == {"age"} and set(attrs) == {"age"}


def test_grouped_file_attributes(tmp_path, monkeypatch):
    path = tmp_path / "table.h5"
    with h5py.File(path, "w") as f:
        f.create_group("prop").create_dataset("rho", data=np.ones(3)).attrs["units"] = "kg/m^3"
    monkeypatch.setattr(gio, "fetch_dataset", lambda name: path)
    data, attrs = gio.load_dataset("any", return_attributes=True)
    np.testing.assert_array_equal(data["prop"]["rho"], np.ones(3))
    assert attrs == {"prop/rho": {"units": "kg/m^3"}}
