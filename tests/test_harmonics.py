"""Tests for gdrift.SphericalHarmonics and gdrift.hydrostatic_figure."""

import h5py
import numpy as np
import pytest

pysh = pytest.importorskip("pyshtools")

import gdrift  # noqa: E402
from gdrift import harmonics  # noqa: E402
from gdrift.harmonics import SphericalHarmonics, hydrostatic_figure  # noqa: E402

# Synthetic values for the tests, of the size of the Earth's.
C20 = -4.84165143790815e-4
R0 = 6378136.3
GM = 3.986004415e14
J2 = 1.0712e-3


def write_sh(path, lmax=4, gm=None, r0=None, sigma=True, **attrs):
    c = np.zeros((lmax + 1, lmax + 1))
    s = np.zeros((lmax + 1, lmax + 1))
    c[0, 0] = 1.0
    c[2, 0] = C20
    c[2, 2] = 2.4e-6
    s[2, 2] = -1.4e-6
    with h5py.File(path, "w") as f:
        f.create_dataset("C", data=c)
        f.create_dataset("S", data=s)
        if sigma:
            f.create_dataset("sigma_C", data=np.full_like(c, 1e-12))
            f.create_dataset("sigma_S", data=np.full_like(s, 1e-12))
        f.attrs["normalisation"] = attrs.pop("normalisation", "4pi")
        f.attrs["csphase"] = attrs.pop("csphase", 1)
        f.attrs["units"] = attrs.pop("units", "1")
        if gm is not None:
            f.attrs["GM"] = gm
        if r0 is not None:
            f.attrs["r0"] = r0
        for k, v in attrs.items():
            f.attrs[k] = v
    return path


def lonlat_xyz(lon, lat, r=6.371e6):
    return r * gdrift.surface.lonlat_to_unit(lon, lat)


def test_from_file_with_potential_reference(tmp_path):
    sh = SphericalHarmonics.from_file(write_sh(tmp_path / "g.h5", gm=GM, r0=R0, tide_system="tide_free"))
    assert isinstance(sh.coeffs, pysh.SHGravCoeffs)
    assert sh.coeffs.gm == GM and sh.coeffs.r0 == R0
    assert sh.coeffs.normalization == "4pi" and sh.coeffs.csphase == 1
    assert sh.coeffs.coeffs[0, 2, 0] == C20
    assert sh.coeffs.errors is not None
    assert sh.units == "1" and sh.tide_system == "tide_free"


def test_from_file_without_potential_reference(tmp_path):
    sh = SphericalHarmonics.from_file(write_sh(tmp_path / "f.h5", sigma=False, units="m", csphase=-1))
    assert type(sh.coeffs).__name__ != "SHGravCoeffs"
    assert isinstance(sh.coeffs, pysh.SHCoeffs)
    assert sh.coeffs.csphase == -1
    assert sh.units == "m" and sh.tide_system is None


@pytest.mark.parametrize("attrs", [{"gm": GM}, {"r0": R0}])
def test_gm_without_r0_is_an_error(tmp_path, attrs):
    with pytest.raises(ValueError, match="GM and r0 must be given together"):
        SphericalHarmonics.from_file(write_sh(tmp_path / "g.h5", **attrs))


def test_other_normalisation_is_refused(tmp_path):
    with pytest.raises(ValueError, match="normalisation"):
        SphericalHarmonics.from_file(write_sh(tmp_path / "g.h5", normalisation="ortho"))


def test_bad_csphase_is_refused(tmp_path):
    with pytest.raises(ValueError, match="csphase"):
        SphericalHarmonics.from_file(write_sh(tmp_path / "g.h5", csphase=0))


def test_at_against_direct_evaluation():
    """C20 only: the 4pi-normalised series is sqrt(5) P2(sin(lat)) C20."""
    c = np.zeros((2, 5, 5))
    c[0, 2, 0] = C20
    for coeffs in (pysh.SHCoeffs.from_array(c), pysh.SHGravCoeffs.from_array(c, gm=GM, r0=R0, set_degree0=False)):
        sh = SphericalHarmonics(coeffs, units="1")
        lat = np.array([-90.0, -30.0, 0.0, 12.5, 45.0, 90.0])
        lon = np.array([0.0, 40.0, -100.0, 170.0, 0.0, 33.0])
        x = np.sin(np.radians(lat))
        expected = np.sqrt(5) * 0.5 * (3 * x**2 - 1) * C20
        np.testing.assert_allclose(sh.at(lonlat_xyz(lon, lat)), expected, rtol=1e-12, atol=1e-18)


def test_at_ignores_the_radius():
    c = np.zeros((2, 5, 5))
    c[0, 2, 0] = C20
    c[0, 3, 1] = 1e-6
    c[1, 2, 2] = -2e-6
    sh = SphericalHarmonics(pysh.SHCoeffs.from_array(c), units="1")
    xyz = lonlat_xyz(np.array([10.0, 200.0]), np.array([20.0, -70.0]))
    np.testing.assert_allclose(sh.at(xyz), sh.at(0.5 * xyz), rtol=1e-14)


def test_constructor_refuses_other_objects():
    with pytest.raises(TypeError):
        SphericalHarmonics(np.zeros((2, 3, 3)), units="1")


@pytest.fixture
def figure_table(monkeypatch):
    table = {"Test": {"J2": J2, "J4": -2.0e-6, "GM": GM, "r0": R0, "citation": "test", "doi": None},
             "TestNoJ4": {"J2": J2, "J4": None, "GM": GM, "r0": R0, "citation": "test", "doi": None}}
    monkeypatch.setattr(harmonics, "HYDROSTATIC_FIGURES", table)
    return table


def test_hydrostatic_figure_conversion(figure_table):
    fig = hydrostatic_figure("Test")
    assert isinstance(fig.coeffs, pysh.SHGravCoeffs)
    assert fig.coeffs.gm == GM and fig.coeffs.r0 == R0 and fig.coeffs.lmax == 4
    c = fig.coeffs.coeffs
    np.testing.assert_allclose(c[0, 2, 0], -J2 / np.sqrt(5), rtol=1e-15)
    np.testing.assert_allclose(c[0, 4, 0], 2.0e-6 / 3, rtol=1e-15)
    assert c[0, 0, 0] == 1.0
    # Zonal: nothing else but degrees 0, 2 and 4 of order 0.
    c = c.copy()
    c[0, [0, 2, 4], 0] = 0
    assert not c.any()
    assert fig.units == "1" and fig.tide_system is None
    assert hydrostatic_figure("TestNoJ4").coeffs.lmax == 2


def test_unknown_hydrostatic_figure():
    with pytest.raises(ValueError, match="Unknown hydrostatic figure"):
        hydrostatic_figure("NoSuchFigure")


def test_correction_workflow(figure_table):
    """The correction of the design, with synthetic numbers: C20 of the geoid height is -32.59 m."""
    c = np.zeros((2, 21, 21))
    c[0, 0, 0] = 1.0
    c[0, 2, 0] = C20
    obs = SphericalHarmonics(pysh.SHGravCoeffs.from_array(c, gm=GM, r0=R0), units="1")
    hyd = hydrostatic_figure("TestNoJ4")

    g = obs.coeffs.pad(20)
    d = g - hyd.coeffs.change_ref(gm=g.gm, r0=g.r0, lmax=20)
    d.set_coeffs(0, [0, 1, 1], [0, 0, 1])
    # Bruns: geoid height N_lm = r0 C_lm, to first order.
    geoid = SphericalHarmonics(pysh.SHCoeffs.from_array(d.coeffs * d.r0), units="m")
    np.testing.assert_allclose(geoid.coeffs.coeffs[0, 2, 0], -32.59, rtol=0, atol=0.01)


def test_exported():
    assert gdrift.SphericalHarmonics is SphericalHarmonics
    assert gdrift.hydrostatic_figure is hydrostatic_figure
