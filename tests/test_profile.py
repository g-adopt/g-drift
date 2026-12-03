import pytest
import numpy as np
from gdrift.profile import SplineProfile


def test_spline_profile_linear():
    """
    Test SplineProfile for linear interpolation behavior.

    1. Randomly selects two points (x0, y0) and (x1, y1).
    2. Checks if `at_depth` returns correct values for these points.
    3. Validates the interpolated value for a mid-point between x0 and x1.
    """

    # Generate two random points
    x0, x1 = np.random.uniform(0, 100, 2)
    y0, y1 = np.random.uniform(0, 100, 2)

    # Ensure x0 < x1 for monotonicity
    if x0 > x1:
        x0, x1 = x1, x0
        y0, y1 = y1, y0

    # Create a SplineProfile
    profile = SplineProfile(depth=np.array([x0, x1]), value=np.array([y0, y1]), spline_type="linear")

    # Check values at x0 and x1
    assert np.isclose(profile.at_depth(x0), y0), f"Value at x0 ({x0}) should be {y0}, got {profile.at_depth(x0)}"
    assert np.isclose(profile.at_depth(x1), y1), f"Value at x1 ({x1}) should be {y1}, got {profile.at_depth(x1)}"

    # Check linear interpolation at the midpoint
    mid_x = (x0 + x1) / 2
    expected_mid_y = (y0 + y1) / 2  # Linear interpolation at the midpoint
    assert np.isclose(profile.at_depth(mid_x), expected_mid_y), (
        f"Interpolated value at midpoint ({mid_x}) should be {expected_mid_y}, got {profile.at_depth(mid_x)}"
    )


def test_spline_profile_extrapolation_enabled():
    """
    Test that SplineProfile correctly extrapolates values when extrapolate=True.
    """
    # Define a simple linear profile
    depths = np.array([0, 100, 200])
    values = np.array([10, 20, 30])

    # Initialize the SplineProfile with extrapolation enabled
    profile = SplineProfile(depth=depths, value=values, extrapolate=True, spline_type="linear")

    # Query a depth outside the range
    depth_outside_range = 300  # Beyond the maximum depth of 200
    expected_value = 40  # Linear extrapolation: slope = (30-20) / (200-100) = 0.1

    # Assert the extrapolated value is as expected
    extrapolated_value = profile.at_depth(depth_outside_range)
    assert np.isclose(extrapolated_value, expected_value), (
        f"Extrapolated value at depth {depth_outside_range} should be {expected_value}, "
        f"but got {extrapolated_value}."
    )


def test_spline_profile_extrapolation_disabled():
    """
    Test that SplineProfile raises an error when extrapolate=False and querying out-of-range values.
    """
    # Define a simple linear profile
    depths = np.array([0, 100, 200])
    values = np.array([10, 20, 30])

    # Initialize the SplineProfile with extrapolation disabled
    profile = SplineProfile(depth=depths, value=values, extrapolate=False, spline_type="linear")

    # Query a depth outside the range
    depth_outside_range = 300  # Beyond the maximum depth of 200

    # Assert that querying out-of-range raises a ValueError
    with pytest.raises(ValueError, match="Depth .* is out of the valid range"):
        profile.at_depth(depth_outside_range)


# ── RadialEarthModel.at ─────────────────────────────────────────────────────

def _radial_model():
    from gdrift.profile import RadialEarthModel
    depth = np.array([0.0, 1000e3, 2000e3])
    density = SplineProfile(depth=depth, value=np.array([3000.0, 4000.0, 5000.0]), name="density")
    vs = SplineProfile(depth=depth[:2], value=np.array([4000.0, 6000.0]), name="vs")
    return RadialEarthModel([density, vs])


def _xyz_at_depth(depth):
    from gdrift.constants import R_earth
    direction = np.array([[0.6, 0.0, 0.8], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    return (R_earth - np.asarray(depth))[:, np.newaxis] * direction[:len(depth)]


def test_radial_at_inside_the_range():
    model = _radial_model()
    xyz = _xyz_at_depth([0.0, 500e3, 1500e3])
    np.testing.assert_allclose(model.at("density", xyz), [3000.0, 3500.0, 4500.0], rtol=1e-9)


def test_radial_at_gives_nan_outside_the_range():
    model = _radial_model()
    xyz = _xyz_at_depth([-10e3, 500e3, 1500e3])
    density = model.at("density", xyz)
    assert np.isnan(density[0]) and np.all(np.isfinite(density[1:]))
    vs = model.at("vs", xyz)
    assert np.isnan(vs[0]) and np.isnan(vs[2])
    np.testing.assert_allclose(vs[1], 5000.0, rtol=1e-9)


def test_radial_at_list_of_labels():
    model = _radial_model()
    xyz = _xyz_at_depth([0.0, 500e3, 1500e3])
    both = model.at(["density", "vs"], xyz)
    assert both.shape == (3, 2)
    np.testing.assert_allclose(both[:, 0], model.at("density", xyz))
    np.testing.assert_allclose(both[:, 1], model.at("vs", xyz))


def test_radial_at_honours_extrapolate():
    from gdrift.profile import RadialEarthModel
    profile = SplineProfile(depth=np.array([0.0, 1000e3]), value=np.array([1.0, 2.0]), name="p", extrapolate=True)
    value = RadialEarthModel(profile).at("p", _xyz_at_depth([2000e3]))
    np.testing.assert_allclose(value, 3.0, rtol=1e-9)
