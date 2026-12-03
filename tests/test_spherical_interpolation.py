"""Tests for the linear interpolation in spherical triangles (gdrift.spherical_interpolation)."""

import numpy as np
import pytest

from gdrift.spherical_interpolation import SphericalLinearInterpolator
from gdrift.utility import fibonacci_sphere


def fibonacci_offset(n):
    """Fibonacci points with the half-index offset, pole axis z, poles not included."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z**2)
    phi = np.pi * (1 + 5**0.5) * i
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def random_directions(n, seed=0):
    q = np.random.default_rng(seed).normal(size=(n, 3))
    return q / np.linalg.norm(q, axis=1)[:, np.newaxis]


def smooth_field(xyz):
    x, y, z = xyz.T
    return x * y + z**2 + np.sin(3 * z)


POINT_SETS = {"fibonacci_sphere": fibonacci_sphere, "fibonacci_offset": fibonacci_offset}


@pytest.fixture(params=list(POINT_SETS), scope="module")
def point_set(request):
    return POINT_SETS[request.param]


def test_constant_field_is_exact(point_set):
    nodes = point_set(2000)
    interp = SphericalLinearInterpolator(nodes)
    vertices, weights = interp.locate(random_directions(5000))
    values = interp.interpolate(np.full(len(nodes), 3.7), vertices, weights)
    np.testing.assert_allclose(values, 3.7, rtol=0, atol=1e-13)


def test_values_at_the_nodes(point_set):
    nodes = point_set(2000)
    interp = SphericalLinearInterpolator(nodes)
    f = smooth_field(interp.nodes)
    # The radius of the query does not matter.
    values = interp.interpolate(f, *interp.locate(6.371e6 * nodes))
    np.testing.assert_allclose(values, f, rtol=0, atol=1e-12)


def test_edge_midpoints_and_poles(point_set):
    nodes = point_set(2000)
    interp = SphericalLinearInterpolator(nodes)
    tri = interp.triangles
    midpoints = interp.nodes[tri[:, 0]] + interp.nodes[tri[:, 1]]
    poles = np.array([[0, 0, 1], [0, 0, -1], [0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0]], dtype=float)
    vertices, weights = interp.locate(np.vstack([midpoints, poles]))
    assert vertices.shape == weights.shape == (len(midpoints) + len(poles), 3)
    assert np.all(weights >= 0)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-14)


def test_weights_reproduce_the_query_direction(point_set):
    nodes = point_set(2000)
    interp = SphericalLinearInterpolator(nodes)
    q = random_directions(3000, seed=4)
    vertices, weights = interp.locate(q)
    projected = np.einsum("mk,mkj->mj", weights, interp.nodes[vertices])
    projected /= np.linalg.norm(projected, axis=1)[:, np.newaxis]
    np.testing.assert_allclose(projected, q, rtol=0, atol=1e-12)


def test_several_fields_at_once(point_set):
    nodes = point_set(1000)
    interp = SphericalLinearInterpolator(nodes)
    fields = np.column_stack([smooth_field(interp.nodes), interp.nodes[:, 0]])
    vertices, weights = interp.locate(random_directions(100))
    both = interp.interpolate(fields, vertices, weights)
    assert both.shape == (100, 2)
    np.testing.assert_allclose(both[:, 1], interp.interpolate(fields[:, 1], vertices, weights), rtol=0, atol=1e-15)


def test_nan_at_a_vertex_gives_nan():
    interp = SphericalLinearInterpolator(fibonacci_offset(500))
    f = smooth_field(interp.nodes)
    f[0] = np.nan
    q = np.vstack([interp.nodes[0], interp.nodes[[0, 1, 2]].mean(axis=0), -interp.nodes[0]])
    vertices, weights = interp.locate(q)
    values = interp.interpolate(f, vertices, weights)
    assert np.isnan(values[0])
    assert np.isnan(values[1]) == np.any(vertices[1] == 0)
    assert np.isfinite(values[2])


@pytest.mark.parametrize("name", list(POINT_SETS))
def test_second_order_convergence(name):
    q = random_directions(20000, seed=1)
    truth = smooth_field(q)
    errors = []
    for n in (2000, 8000):
        interp = SphericalLinearInterpolator(POINT_SETS[name](n))
        values = interp.interpolate(smooth_field(interp.nodes), *interp.locate(q))
        errors.append(np.sqrt(np.mean((values - truth) ** 2)))
    assert errors[0] / errors[1] > 3.0


def test_regional_point_set_is_refused():
    nodes = fibonacci_offset(20000)
    cap = nodes[nodes[:, 2] > np.cos(np.radians(30))]
    with pytest.raises(ValueError, match="whole sphere"):
        SphericalLinearInterpolator(cap)


def test_duplicate_points_are_refused():
    nodes = fibonacci_offset(500)
    with pytest.raises(ValueError, match="duplicate"):
        SphericalLinearInterpolator(np.vstack([nodes, 2 * nodes[:5]]))


def test_many_random_queries_are_located():
    interp = SphericalLinearInterpolator(fibonacci_sphere(65341))
    vertices, weights = interp.locate(random_directions(100_000, seed=7))
    assert np.all(weights >= 0)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-14)
