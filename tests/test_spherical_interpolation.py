"""Tests for the linear interpolation in spherical triangles (gdrift.spherical_interpolation)."""

import numpy as np
import pytest

from gdrift import spherical_interpolation as si
from gdrift.spherical_interpolation import NotGlobalError, RepeatedDirectionsError, SphericalLinearInterpolator
from gdrift.utility import fibonacci_sphere


def fibonacci_offset(n):
    """Fibonacci points with the half-index offset, pole axis z, poles not included."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z**2)
    phi = np.pi * (1 + 5**0.5) * i
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def lonlat(lon, lat):
    lon, lat = np.broadcast_arrays(np.radians(lon), np.radians(lat))
    lon, lat = lon.ravel(), lat.ravel()
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def latlon_grid(spacing, repeat_poles=False):
    """Node-registered grid with one point at each pole (or a full ring of points there)."""
    lons = np.arange(0.0, 360.0 - 1e-9, spacing)
    if repeat_poles:
        return np.vstack([lonlat(lons, lat) for lat in np.arange(-90.0, 90.0 + 1e-9, spacing)])
    rings = [lonlat(lons, lat) for lat in np.arange(-90.0 + spacing, 90.0 - spacing / 2, spacing)]
    return np.vstack([lonlat(0.0, -90.0)] + rings + [lonlat(0.0, 90.0)])


def random_directions(n, seed=0):
    q = np.random.default_rng(seed).normal(size=(n, 3))
    return q / np.linalg.norm(q, axis=1)[:, np.newaxis]


def smooth_field(xyz):
    x, y, z = xyz.T
    return x * y + z**2 + np.sin(3 * z)


def graded_density():
    """Fibonacci points whose density changes smoothly with latitude (about 3 times)."""
    p = fibonacci_offset(4000)
    z = p[:, 2]
    zz = np.sign(z) * np.abs(z) ** 0.6
    scale = np.sqrt(1 - zz**2) / np.sqrt(np.maximum(1 - z**2, 1e-300))
    return np.column_stack([p[:, :2] * scale[:, np.newaxis], zz])


def refined_cap():
    """1,000 Fibonacci points with a 20-degree cap refined by a factor of about 6 in spacing."""
    coarse, dense = fibonacci_offset(1000), fibonacci_offset(40000)
    cos20 = np.cos(np.radians(20))
    return np.vstack([coarse[coarse[:, 2] <= cos20], dense[dense[:, 2] > cos20]])


POINT_SETS = {
    "fibonacci_sphere": lambda: fibonacci_sphere(2000),
    "fibonacci_offset": lambda: fibonacci_offset(2000),
    "latlon_grid": lambda: latlon_grid(4.0),
    "graded_density": graded_density,
    "refined_cap": refined_cap,
}


@pytest.mark.parametrize("name", list(POINT_SETS))
def test_locate_and_interpolate(name, monkeypatch):
    interp = SphericalLinearInterpolator(POINT_SETS[name]())
    nodes, tri = interp.nodes, interp.triangles
    f = smooth_field(nodes)
    two = np.column_stack([np.full(len(nodes), 3.7), f])

    # At the nodes, at any radius: the node values.
    np.testing.assert_allclose(interp.interpolate(f, *interp.locate(6.371e6 * nodes)), f, rtol=0, atol=1e-12)

    # Edge midpoints, the poles and random directions are found, with weights >= 0 that sum to 1
    # and that give back the query direction.
    poles = np.array([[0, 0, 1], [0, 0, -1], [0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0]], dtype=float)
    q = np.vstack([nodes[tri[:, 0]] + nodes[tri[:, 1]], poles, random_directions(50_000, seed=1)])
    q /= np.linalg.norm(q, axis=1)[:, np.newaxis]
    vertices, weights = interp.locate(q)
    assert vertices.shape == weights.shape == (len(q), 3)
    assert np.all(weights >= 0)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-14)
    projected = np.einsum("mk,mkj->mj", weights, nodes[vertices])
    np.testing.assert_allclose(projected / np.linalg.norm(projected, axis=1)[:, np.newaxis], q, rtol=0, atol=1e-12)

    # One and two fields: a constant is exact, and each column equals its own interpolation.
    both = interp.interpolate(two, vertices, weights)
    assert both.shape == (len(q), 2)
    np.testing.assert_allclose(both[:, 0], 3.7, rtol=0, atol=1e-13)
    np.testing.assert_allclose(both[:, 1], interp.interpolate(f, vertices, weights), rtol=0, atol=1e-15)

    # The walk (one candidate only) and the search over all triangles (no walk) give the same values.
    monkeypatch.setattr(si, "N_CANDIDATES", 1)
    np.testing.assert_allclose(interp.interpolate(f, *interp.locate(q)), both[:, 1], rtol=0, atol=1e-12)
    monkeypatch.setattr(si, "MAX_WALK_STEPS", 0)
    q_few = q[-2000:]
    np.testing.assert_allclose(interp.interpolate(f, *interp.locate(q_few)), both[-2000:, 1], rtol=0, atol=1e-12)
    monkeypatch.undo()

    # NaN at node a: NaN inside its triangles, but a value at the other nodes of these triangles
    # and on their edges that do not touch a (there a has weight 0).
    a, b, c = tri[0]
    g = f.copy()
    g[a] = np.nan
    at = np.vstack([nodes[a], nodes[[a, b, c]].mean(axis=0), nodes[b], nodes[b] + nodes[c]])
    values = interp.interpolate(g, *interp.locate(at))
    assert np.isnan(values[0]) and np.isnan(values[1])
    np.testing.assert_allclose(values[2], f[b], rtol=1e-12)
    np.testing.assert_allclose(values[3], 0.5 * (f[b] + f[c]), rtol=0, atol=0.05)


def test_second_order_convergence():
    q = random_directions(20000, seed=1)
    truth = smooth_field(q)
    for make in (fibonacci_sphere, fibonacci_offset):
        errors = []
        for n in (2000, 8000):
            interp = SphericalLinearInterpolator(make(n))
            values = interp.interpolate(smooth_field(interp.nodes), *interp.locate(q))
            errors.append(np.sqrt(np.mean((values - truth) ** 2)))
        assert errors[0] / errors[1] > 3.0, make.__name__


def _cap():
    nodes = fibonacci_offset(20000)
    return nodes[nodes[:, 2] > np.cos(np.radians(30))]


@pytest.mark.parametrize("points, error", [
    (_cap, NotGlobalError),
    (lambda: latlon_grid(4.0, repeat_poles=True), RepeatedDirectionsError),
    (lambda: np.vstack([fibonacci_offset(500), 2 * fibonacci_offset(500)[:5]]), RepeatedDirectionsError),
], ids=["cap_30_degrees", "repeated_poles", "repeated_points"])
def test_refused_point_sets(points, error):
    with pytest.raises(error):
        SphericalLinearInterpolator(points())
