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


def layered_model(unit, **kwargs):
    """Stack the same unit vectors at each depth, one layer after the other."""
    coords = np.vstack([unit * (R_earth - d) for d in DEPTHS])
    model = gdrift.EarthModel3D(**kwargs)
    model.set_coordinates(coords)
    model.add_quantity("f", smooth_field(coords))
    model.add_quantity("g", coords[:, 0] / R_earth)
    return model


def idw_reference(unit, values, query_unit, k=8):
    """Lateral IDW (1/d^2, k neighbours) on one layer: the step used for refused point sets."""
    d, i = cKDTree(unit).query(query_unit, k=k)
    w = 1.0 / d**2
    w /= w.sum(axis=1, keepdims=True)
    return (w * values[i]).sum(axis=1)


def random_unit(n, seed):
    q = np.random.default_rng(seed).normal(size=(n, 3))
    return q / np.linalg.norm(q, axis=1)[:, np.newaxis]


@pytest.fixture(scope="module")
def model():
    # The node spacing is about 360 km, so the maximum distance is above it.
    return layered_model(fibonacci_sphere(N_LATERAL), default_max_distance=1000e3)


def test_layered_at(model):
    assert model._interpolation_mode() == "triangles"
    assert model._n_layers == len(DEPTHS) and model._n_points_per_layer == N_LATERAL

    # Node values
    xyz = model.coordinates[::97]
    np.testing.assert_allclose(model.at("f", xyz), model.available_fields["f"][::97], rtol=0, atol=1e-12)

    # A list of labels gives the columns of the single labels
    xyz = random_unit(50, seed=6) * (R_earth - 600e3)
    both = model.at(["f", "g"], xyz)
    assert both.shape == (50, 2)
    np.testing.assert_allclose(both[:, 0], model.at("f", xyz), rtol=0, atol=1e-14)
    np.testing.assert_allclose(both[:, 1], model.at("g", xyz), rtol=0, atol=1e-14)

    # Linear in radius between two layers
    q = random_unit(200, seed=5)
    r_above, r_below = R_earth - DEPTHS[0], R_earth - DEPTHS[1]
    expected = 0.3 * model.at("f", q * r_above) + 0.7 * model.at("f", q * r_below)
    np.testing.assert_allclose(model.at("f", q * (0.3 * r_above + 0.7 * r_below)), expected, rtol=0, atol=1e-12)

    # On a layer, the error is less than half that of the lateral IDW step
    q = random_unit(5000, seed=3)
    xyz = q * (R_earth - DEPTHS[1])
    truth = smooth_field(xyz)
    unit = fibonacci_sphere(N_LATERAL)
    idw = idw_reference(unit, smooth_field(unit * (R_earth - DEPTHS[1])), q)
    err_p1 = np.sqrt(np.mean((model.at("f", xyz) - truth) ** 2))
    err_idw = np.sqrt(np.mean((idw - truth) ** 2))
    assert err_p1 < 0.5 * err_idw


def test_out_of_range():
    model = layered_model(fibonacci_sphere(500), default_max_distance=150e3)
    assert model._interpolation_mode() == "triangles"
    unit = model.coordinates[:500] / np.linalg.norm(model.coordinates[:500], axis=1)[:, np.newaxis]
    a, b, c = model._lateral_interpolator.triangles[0]
    centre = unit[[a, b, c]].mean(axis=0)
    centre /= np.linalg.norm(centre)
    top = R_earth - DEPTHS[0]
    xyz = np.vstack([
        unit[a] * (R_earth - DEPTHS[1]),  # at a node: a value
        centre * (R_earth - DEPTHS[1]),  # more than 150 km from the vertices: NaN
        unit[a] * (top + 100e3),  # above the top layer, within the distance: a value
        unit[a] * (top + 200e3),  # above the top layer, beyond the distance: NaN
    ])
    values = model.at("f", xyz)
    np.testing.assert_array_equal(np.isnan(values), [False, True, False, True])
    assert np.all(np.isfinite(model.at("f", xyz, extrapolate=True)))


def test_kernel_rules(model):
    xyz = random_unit(5, seed=9) * (R_earth - 300e3)
    # Global layered data: kernel arguments are refused
    with pytest.raises(ValueError, match="linearly in spherical triangles"):
        model.at("f", xyz, kernel="wendland")
    with pytest.raises(ValueError, match="linearly in spherical triangles"):
        model.at("f", xyz, support_radius=1e5)

    # Regional layers (a 60-degree cap is missing): lateral IDW with a warning, and the kernel is used
    unit = fibonacci_sphere(20000)
    holed = unit[unit[:, 2] < np.cos(np.radians(70))]
    regional = layered_model(holed, default_max_distance=500e3)
    with pytest.warns(UserWarning, match="inverse distance weights.*whole sphere"):
        assert regional._interpolation_mode() == "layer_idw"
    q = holed[::50] + 0.01
    q /= np.linalg.norm(q, axis=1)[:, np.newaxis]
    xyz = q * (R_earth - DEPTHS[2])
    values = regional.at("f", xyz)
    np.testing.assert_allclose(values, idw_reference(holed, smooth_field(holed * (R_earth - DEPTHS[2])), q),
                               rtol=1e-12)
    wendland = regional.at("f", xyz, kernel="wendland", support_radius=300e3)
    assert np.all(np.isfinite(wendland)) and not np.allclose(wendland, values)
    with pytest.raises(ValueError, match="Unknown kernel"):
        regional.at("f", xyz, kernel="nonsense")
