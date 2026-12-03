"""Tests for gdrift.FibonacciGrid (fields on the sphere at Fibonacci points)."""

import h5py
import numpy as np
import pytest

from gdrift.spherical_interpolation import NotGlobalError
from gdrift.surface import FibonacciGrid
from gdrift.utility import lonlat_to_unit


def fibonacci(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z**2)
    phi = np.pi * (1 + 5**0.5) * i
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def age(unit):
    x, y, z = unit.T
    return 100.0 + 50.0 * x * y + 30.0 * np.sin(3 * z)


def depth(unit):
    return 1e5 * (1.0 + unit[:, 2] ** 2)


def write_grid(path, n=5000, units=("Myr", "m"), coordinates_name="coordinates", nan_node=None):
    """Write a fibonacci_grid file with the coordinates stored at the radius of the Earth."""
    unit = fibonacci(n)
    ages = age(unit)
    if nan_node is not None:
        ages[nan_node] = np.nan
    with h5py.File(path, "w") as f:
        f.create_dataset(coordinates_name, data=6.371e6 * unit)
        for name, values, u in (("age", ages, units[0]), ("lab_depth", depth(unit), units[1])):
            d = f.create_dataset(name, data=values)
            if u is not None:
                d.attrs["units"] = u
        f.attrs["citation"] = "synthetic"
    return path


def random_unit(n, seed=0):
    q = np.random.default_rng(seed).normal(size=(n, 3))
    return q / np.linalg.norm(q, axis=1)[:, np.newaxis]


def test_from_file_and_at(tmp_path):
    grid = FibonacciGrid.from_file(write_grid(tmp_path / "grid.h5", nan_node=10))
    unit = fibonacci(5000)

    assert grid.labels == ["age", "lab_depth"]
    assert grid.units("age") == "Myr" and grid.units("lab_depth") == "m"
    assert grid.metadata["citation"] == "synthetic"
    np.testing.assert_allclose(grid.coordinates, unit, rtol=0, atol=1e-15)
    np.testing.assert_allclose(grid.values("lab_depth"), depth(unit), rtol=0)

    # One label and a list of labels, the radius ignored
    q = random_unit(100)
    one = grid.at("lab_depth", 6.371e6 * q)
    both = grid.at(["lab_depth", "age"], 3.5e6 * q)
    assert one.shape == (100,) and both.shape == (100, 2)
    np.testing.assert_allclose(both[:, 0], one, rtol=1e-14)
    np.testing.assert_allclose(one, depth(q), rtol=1e-3)
    np.testing.assert_allclose(grid.at("lab_depth", unit), depth(unit), rtol=1e-13)

    # A single point gives a scalar, or one value per label
    assert grid.at("age", [0.0, 0.0, 1.0]).shape == ()
    assert grid.at(["age", "lab_depth"], [[0.0, 0.0, 1.0]]).shape == (2,)

    # Geocentric longitude and latitude in degrees
    lon, lat = np.array([0.0, 90.0, -45.0, 170.0]), np.array([0.0, 30.0, -60.0, 89.0])
    np.testing.assert_allclose(grid.at_lonlat("age", lon, lat), grid.at("age", lonlat_to_unit(lon, lat)), rtol=0)
    np.testing.assert_allclose(lonlat_to_unit([90.0, 0.0], [0.0, 90.0]), [[0, 1, 0], [0, 0, 1]], atol=1e-15)

    # NaN at node 10: NaN near it, a value at its neighbours and far away
    near = unit[10] + 1e-4 * random_unit(20, seed=2)
    assert np.all(np.isnan(grid.at("age", near)))
    neighbours = np.unique(grid._interpolator.triangles[np.any(grid._interpolator.triangles == 10, axis=1)])
    neighbours = neighbours[neighbours != 10]
    np.testing.assert_allclose(grid.at("age", unit[neighbours]), age(unit[neighbours]), rtol=1e-13)
    assert np.isfinite(grid.at("age", -unit[10]))

    # A hole of 20 degrees around the z axis: with a distance limit NaN inside, values outside
    holed = unit[unit[:, 2] < np.cos(np.radians(20))]
    q = random_unit(2000, seed=4)
    angle = np.degrees(np.arccos(q[:, 2]))
    limited = FibonacciGrid(holed, {"age": age(holed)}, {"age": "Myr"}, max_distance=300e3).at("age", q)
    unlimited = FibonacciGrid(holed, {"age": age(holed)}, {"age": "Myr"}).at("age", q)
    assert np.all(np.isnan(limited[angle < 15])) and np.all(np.isfinite(unlimited))
    assert np.all(np.isfinite(limited[angle > 21]))
    np.testing.assert_array_equal(limited[angle > 21], unlimited[angle > 21])
    assert FibonacciGrid.from_file(write_grid(tmp_path / "limited.h5"), max_distance=300e3).max_distance == 300e3


def _cap():
    unit = fibonacci(5000)
    return unit[unit[:, 2] > np.cos(np.radians(40))]


@pytest.mark.parametrize("case, error, match", [
    ("missing_units", ValueError, "'lab_depth' has no attribute 'units'"),
    ("missing_coordinates", ValueError, "'coordinates' is missing"),
    ("shape_mismatch", ValueError, "shape"),
    ("unknown_label", ValueError, "Unknown quantities"),
    ("cap", NotGlobalError, "whole sphere"),
])
def test_invalid_input(tmp_path, case, error, match):
    with pytest.raises(error, match=match):
        if case == "missing_units":
            FibonacciGrid.from_file(write_grid(tmp_path / "g.h5", units=("Myr", None)))
        elif case == "missing_coordinates":
            FibonacciGrid.from_file(write_grid(tmp_path / "g.h5", coordinates_name="xyz"))
        elif case == "shape_mismatch":
            FibonacciGrid(fibonacci(100), {"age": np.zeros(99)}, {"age": "Myr"})
        elif case == "unknown_label":
            FibonacciGrid(fibonacci(100), {"age": np.zeros(100)}, {"age": "Myr"}).at("nope", [[1.0, 0.0, 0.0]])
        elif case == "cap":
            FibonacciGrid(_cap(), {"age": age(_cap())}, {"age": "Myr"})
