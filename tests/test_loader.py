"""Tests for gdrift.load, the layout check of the registry, and the array attributes of load_dataset."""

import json

import h5py
import numpy as np
import pytest

import gdrift
from gdrift import datasetnames
from gdrift import io as gio
from gdrift import loader
from gdrift.datasetnames import Dataset, DatasetRegistry, DatasetType, LAYOUTS


def fibonacci(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z**2)
    phi = np.pi * (1 + 5**0.5) * i
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def write_file(path, layout):
    """Write the smallest valid file of a layout."""
    with h5py.File(path, "w") as f:
        if layout == "fibonacci_grid":
            unit = fibonacci(500)
            f.create_dataset("coordinates", data=unit)
            f.create_dataset("age", data=unit[:, 2]).attrs["units"] = "Myr"
            f.attrs["citation"] = "synthetic"
        elif layout == "spherical_harmonics":
            f.create_dataset("C", data=np.eye(3))
            f.create_dataset("S", data=np.zeros((3, 3)))
            f.attrs.update({"normalisation": "4pi", "csphase": 1, "units": "1"})
        elif layout == "points":
            for name in ("lon", "lat", "value", "lower", "upper"):
                f.create_dataset(name, data=np.zeros(2))
            f.create_dataset("kind", data=np.zeros(2, dtype=int))
            f.attrs.update({"kind_names": json.dumps({"0": "a"}), "loading": "air", "datum": "x", "units": "m"})
    return path


def fake_dataset(name, layout):
    return Dataset(name=name, dataset_type=DatasetType.SURFACE_FIELD, source="synthetic",
                   utility=LAYOUTS.get(layout), layout=layout)


@pytest.mark.parametrize("layout", list(LAYOUTS) + ["no_layout", "unknown_name"])
def test_load(tmp_path, monkeypatch, layout):
    if layout == "spherical_harmonics":
        pytest.importorskip("pyshtools")
    registry = DatasetRegistry([fake_dataset(f"2d_{lay}", lay) for lay in LAYOUTS]
                               + [Dataset(name="2d_no_layout", dataset_type=DatasetType.SURFACE_FIELD,
                                          source="synthetic")])
    monkeypatch.setattr(loader, "DATASET_REGISTRY", registry)
    monkeypatch.setattr(loader, "fetch_dataset", lambda name: write_file(tmp_path / f"{name}.h5", layout))
    if layout in LAYOUTS:
        assert type(gdrift.load(f"2d_{layout}")) is loader.LAYOUT_CLASSES[layout]
        assert loader.LAYOUT_CLASSES[layout].__name__ == LAYOUTS[layout].value
    else:
        with pytest.raises(ValueError, match="fibonacci_grid, spherical_harmonics, points"):
            gdrift.load(f"2d_{layout}")


@pytest.mark.parametrize("entry, match", [
    ({"utility": "POINT_OBSERVATIONS", "layout": "fibonacci_grid"}, "needs the utility FIBONACCI_GRID"),
    ({"layout": "points"}, "needs the utility POINT_OBSERVATIONS"),
    ({"utility": "FIBONACCI_GRID", "layout": "latlon_grid"}, "unknown layout"),
], ids=["wrong_utility", "no_utility", "unknown_layout"])
def test_registry_refuses_a_wrong_layout(monkeypatch, entry, match):
    manifest = {"datasets": [{"name": "2d_x", "type": "SURFACE_FIELD", "source": "synthetic", **entry}]}
    monkeypatch.setattr(datasetnames, "_load_manifest", lambda: manifest)
    with pytest.raises(ValueError, match=match):
        datasetnames._build_registry_from_manifest()


def test_load_dataset_returns(tmp_path, monkeypatch):
    flat = write_file(tmp_path / "flat.h5", "fibonacci_grid")
    grouped = tmp_path / "table.h5"
    with h5py.File(grouped, "w") as f:
        f.create_group("prop").create_dataset("rho", data=np.ones(3)).attrs["units"] = "kg/m^3"
    files = {"flat": flat, "grouped": grouped}
    monkeypatch.setattr(gio, "fetch_dataset", lambda name: files[name])

    # The return values without the new keyword are unchanged
    data = gio.load_dataset("flat")
    assert isinstance(data, dict) and set(data) == {"coordinates", "age"}
    data, meta = gio.load_dataset("flat", return_metadata=True)
    assert meta["citation"] == "synthetic"

    # Array attributes, also with the file attributes and for some arrays only
    data, attrs = gio.load_dataset("flat", return_attributes=True)
    assert attrs == {"coordinates": {}, "age": {"units": "Myr"}}
    data, meta, attrs = gio.load_dataset("flat", return_metadata=True, return_attributes=True)
    assert meta["citation"] == "synthetic" and attrs["age"]["units"] == "Myr"
    data, attrs = gio.load_dataset("flat", table_names=["age"], return_attributes=True)
    assert set(data) == {"age"} and set(attrs) == {"age"}

    # A grouped file names the arrays "group/name"
    data, attrs = gio.load_dataset("grouped", return_attributes=True)
    np.testing.assert_array_equal(data["prop"]["rho"], np.ones(3))
    assert attrs == {"prop/rho": {"units": "kg/m^3"}}

    # String attributes as str, bytes or a length-1 array of bytes
    for value in ("m", b"m", np.bytes_("m"), np.array([b"m"])):
        assert gio.attribute_str(value) == "m"
