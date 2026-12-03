"""Tests for the layered path of EarthModel3D.at: linear in spherical triangles, then in radius."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

import gdrift
from gdrift.constants import R_earth
from gdrift.utility import fibonacci_sphere

N_LATERAL = 4000
DEPTHS = np.array([100e3, 400e3, 800e3, 1500e3])


def smooth_field(xyz):
    """A smooth field with lateral and radial variation."""
    r = np.linalg.norm(xyz, axis=1)
    x, y, z = (xyz / r[:, np.newaxis]).T
    return (x * y + z**2 + np.sin(3 * z)) * (1 + 0.3 * r / R_earth)


def layered_coordinates(unit, depths=DEPTHS):
    """Stack the same unit vectors at each depth, one layer after the other."""
    return np.vstack([unit * (R_earth - d) for d in depths])


def layered_model(unit, **kwargs):
    coords = layered_coordinates(unit)
    model = gdrift.EarthModel3D(**kwargs)
    model.set_coordinates(coords)
    model.add_quantity("f", smooth_field(coords))
    model.add_quantity("g", coords[:, 0] / R_earth)
    return model


def idw_reference(unit, values_by_layer, query_unit, k=8):
    """Lateral IDW (1/d^2, k neighbours) as the layered path used before linear triangles."""
    d, i = cKDTree(unit).query(query_unit, k=k)
    w = 1.0 / d**2
    w /= w.sum(axis=1, keepdims=True)
    return np.array([(w * v[i]).sum(axis=1) for v in values_by_layer])


def random_unit(n, seed):
    q = np.random.default_rng(seed).normal(size=(n, 3))
    return q / np.linalg.norm(q, axis=1)[:, np.newaxis]


@pytest.fixture(scope="module")
def model():
    # The node spacing is about 360 km, so the maximum distance is above it.
    return layered_model(fibonacci_sphere(N_LATERAL), default_max_distance=1000e3)


def test_layers_detected_and_triangles_used(model):
    assert model._uses_linear_triangles()
    assert model._n_layers == len(DEPTHS)
    assert model._n_points_per_layer == N_LATERAL


def test_linear_triangles_beat_idw_on_a_layer(model):
    unit = fibonacci_sphere(N_LATERAL)
    q = random_unit(5000, seed=3)
    depth = DEPTHS[1]
    xyz = q * (R_earth - depth)
    truth = smooth_field(xyz)
    p1 = model.at("f", xyz)
    layer_values = smooth_field(unit * (R_earth - depth))
    idw = idw_reference(unit, [layer_values], q)[0]
    err_p1 = np.sqrt(np.mean((p1 - truth) ** 2))
    err_idw = np.sqrt(np.mean((idw - truth) ** 2))
    assert err_p1 < 0.5 * err_idw


def test_between_layers_is_linear_in_radius(model):
    q = random_unit(200, seed=5)
    r_above, r_below = R_earth - DEPTHS[0], R_earth - DEPTHS[1]
    t = 0.3
    xyz = q * (t * r_above + (1 - t) * r_below)
    expected = t * model.at("f", q * r_above) + (1 - t) * model.at("f", q * r_below)
    np.testing.assert_allclose(model.at("f", xyz), expected, rtol=0, atol=1e-12)


def test_values_at_the_nodes(model):
    xyz = model.coordinates[::97]
    np.testing.assert_allclose(model.at("f", xyz), model.available_fields["f"][::97], rtol=0, atol=1e-12)


def test_list_of_labels(model):
    xyz = random_unit(50, seed=6) * (R_earth - 600e3)
    both = model.at(["f", "g"], xyz)
    assert both.shape == (50, 2)
    np.testing.assert_allclose(both[:, 0], model.at("f", xyz), rtol=0, atol=1e-14)
    np.testing.assert_allclose(both[:, 1], model.at("g", xyz), rtol=0, atol=1e-14)


def test_radial_range_gives_nan(model):
    q = random_unit(3, seed=8)
    top = R_earth - DEPTHS[0]
    inside = model.at("f", q * (top + 900e3))
    outside = model.at("f", q * (top + 1100e3))
    assert np.all(np.isfinite(inside))
    assert np.all(np.isnan(outside))
    assert np.all(np.isfinite(model.at("f", q * (top + 1100e3), extrapolate=True)))


def test_lateral_distance_gives_nan():
    """With a small maximum distance, points in the middle of a triangle get NaN."""
    model = layered_model(fibonacci_sphere(500), default_max_distance=20e3)
    assert model._uses_linear_triangles()
    unit = model._lateral_interpolator.nodes
    tri = model._lateral_interpolator.triangles[0]
    centre = unit[tri].mean(axis=0)
    r = R_earth - DEPTHS[1]
    xyz = np.vstack([unit[tri[0]] * r, centre / np.linalg.norm(centre) * r])
    values = model.at("f", xyz)
    assert np.isfinite(values[0]) and np.isnan(values[1])
    assert np.all(np.isfinite(model.at("f", xyz, extrapolate=True)))


def test_kernel_argument_is_refused(model):
    xyz = random_unit(5, seed=9) * (R_earth - 300e3)
    with pytest.raises(ValueError, match="linearly in spherical triangles"):
        model.at("f", xyz, kernel="wendland")
    with pytest.raises(ValueError, match="linearly in spherical triangles"):
        model.at("f", xyz, support_radius=1e5)


def test_regional_layers_keep_idw():
    """A regional layered model uses the lateral IDW step and ignores the kernel."""
    unit = fibonacci_sphere(20000)
    cap = unit[unit[:, 2] > np.cos(np.radians(30))]
    model = layered_model(cap, default_max_distance=500e3)
    assert not model._uses_linear_triangles()
    q = cap[::50] + 0.01
    q /= np.linalg.norm(q, axis=1)[:, np.newaxis]
    depth = DEPTHS[2]
    values = model.at("f", q * (R_earth - depth))
    expected = idw_reference(cap, [smooth_field(cap * (R_earth - depth))], q)[0]
    np.testing.assert_allclose(values, expected, rtol=1e-12)
    np.testing.assert_allclose(model.at("f", q * (R_earth - depth), kernel="wendland"), values, rtol=0)
