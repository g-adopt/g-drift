"""Tests for gdrift.FibonacciGrid (fields on the sphere at Fibonacci points)."""

import h5py
import numpy as np
import pytest

import gdrift
from gdrift.surface import FibonacciGrid, lonlat_to_unit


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


def write_grid(path, n=5000, scale=6.371e6, units=("Myr", "m"), coordinates_name="coordinates"):
    """Write a fibonacci_grid file; the coordinates are stored with radius `scale`."""
    unit = fibonacci(n)
    with h5py.File(path, "w") as f:
        f.create_dataset(coordinates_name, data=scale * unit)
        for name, values, u in (("age", age(unit), units[0]), ("lab_depth", depth(unit), units[1])):
            d = f.create_dataset(name, data=values)
            if u is not None:
                d.attrs["units"] = u
        f.attrs["citation"] = "synthetic"
    return path


def random_unit(n, seed=0):
    q = np.random.default_rng(seed).normal(size=(n, 3))
    return q / np.linalg.norm(q, axis=1)[:, np.newaxis]


@pytest.fixture
def grid(tmp_path):
    return FibonacciGrid.from_file(write_grid(tmp_path / "grid.h5"))


def test_from_file(grid):
    assert grid.labels == ["age", "lab_depth"]
    assert grid.units("age") == "Myr" and grid.units("lab_depth") == "m"
    np.testing.assert_allclose(np.linalg.norm(grid.coordinates, axis=1), 1.0, rtol=0, atol=1e-15)
    assert grid.metadata["citation"] == "synthetic"


def test_at_one_label_and_a_list(grid):
    xyz = random_unit(100) * 6.371e6
    one = grid.at("age", xyz)
    both = grid.at(["age", "lab_depth"], xyz)
    assert one.shape == (100,)
    assert both.shape == (100, 2)
    np.testing.assert_allclose(both[:, 0], one, rtol=1e-14)
    np.testing.assert_allclose(one, age(random_unit(100)), rtol=0, atol=0.5)


def test_at_the_nodes(grid):
    np.testing.assert_allclose(grid.at("age", grid.coordinates), age(grid.coordinates), rtol=1e-13)


def test_radius_is_ignored(grid):
    q = random_unit(50, seed=1)
    np.testing.assert_allclose(grid.at("age", q), grid.at("age", 3.5e6 * q), rtol=1e-14)


def test_single_point_shape(grid):
    assert grid.at("age", [0.0, 0.0, 1.0]).shape == ()
    assert grid.at(["age", "lab_depth"], [[0.0, 0.0, 1.0]]).shape == (2,)


def test_nan_at_a_vertex(tmp_path):
    unit = fibonacci(2000)
    values = age(unit)
    values[10] = np.nan
    grid = FibonacciGrid(unit, {"age": values}, {"age": "Myr"})
    # Every query near node 10 lies in a triangle with node 10 as a vertex.
    q = unit[10] + 1e-4 * random_unit(20, seed=2)
    assert np.all(np.isnan(grid.at("age", q)))
    assert np.isfinite(grid.at("age", -unit[10]))


def test_at_lonlat(grid):
    lon = np.array([0.0, 90.0, -45.0, 170.0])
    lat = np.array([0.0, 30.0, -60.0, 89.0])
    np.testing.assert_allclose(grid.at_lonlat("age", lon, lat), grid.at("age", lonlat_to_unit(lon, lat)), rtol=0)
    np.testing.assert_allclose(lonlat_to_unit(90.0, 0.0), [[0.0, 1.0, 0.0]], atol=1e-15)
    np.testing.assert_allclose(lonlat_to_unit(0.0, 90.0), [[0.0, 0.0, 1.0]], atol=1e-15)


def test_second_order_convergence():
    q = random_unit(20000, seed=3)
    errors = []
    for n in (2000, 8000):
        grid = FibonacciGrid(fibonacci(n), {"age": age(fibonacci(n))}, {"age": "Myr"})
        errors.append(np.sqrt(np.mean((grid.at("age", q) - age(q)) ** 2)))
    assert errors[0] / errors[1] > 3.0


def test_missing_units(tmp_path):
    with pytest.raises(ValueError, match="'lab_depth' has no attribute 'units'"):
        FibonacciGrid.from_file(write_grid(tmp_path / "g.h5", units=("Myr", None)))


def test_missing_coordinates(tmp_path):
    with pytest.raises(ValueError, match="'coordinates' is missing"):
        FibonacciGrid.from_file(write_grid(tmp_path / "g.h5", coordinates_name="xyz"))


def test_shape_mismatch():
    unit = fibonacci(100)
    with pytest.raises(ValueError, match="shape"):
        FibonacciGrid(unit, {"age": np.zeros(99)}, {"age": "Myr"})


def test_unknown_label(grid):
    with pytest.raises(ValueError, match="Unknown quantities"):
        grid.at("nope", [[1.0, 0.0, 0.0]])


def test_regional_points_are_refused():
    unit = fibonacci(5000)
    cap = unit[unit[:, 2] > 0.8]
    with pytest.raises(ValueError, match="whole sphere"):
        FibonacciGrid(cap, {"age": age(cap)}, {"age": "Myr"})


def test_exported():
    assert gdrift.FibonacciGrid is FibonacciGrid
