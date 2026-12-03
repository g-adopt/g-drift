"""Tests for gdrift.SphericalHarmonics, including its hydrostatic figures."""

import sys

import h5py
import numpy as np
import pytest
from scipy.special import factorial, lpmv

pysh = pytest.importorskip("pyshtools")

from gdrift import harmonics  # noqa: E402
from gdrift.harmonics import SphericalHarmonics  # noqa: E402
from gdrift.utility import lonlat_to_unit  # noqa: E402

# Synthetic values for the tests, of the size of the Earth's.
C20 = -4.84165143790815e-4
R0 = 6378136.3
GM = 3.986004415e14
J2 = 1.0712e-3


def write_sh(path, lmax=4, gm=None, r0=None, sigma=("C", "S"), arrays=("C", "S"), **attrs):
    """Write a spherical_harmonics file with C00 = 0, so that a change of C00 is seen."""
    c = np.zeros((lmax + 1, lmax + 1))
    s = np.zeros((lmax + 1, lmax + 1))
    c[2, 0] = C20
    c[2, 2] = 2.4e-6
    s[2, 2] = -1.4e-6
    with h5py.File(path, "w") as f:
        for name, values in (("C", c), ("S", s)):
            if name in arrays:
                f.create_dataset(name, data=values)
            if name in sigma:
                f.create_dataset(f"sigma_{name}", data=np.full_like(values, 1e-12))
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


@pytest.mark.parametrize("reference", [True, False], ids=["with_gm_r0", "without_gm_r0"])
def test_from_file(tmp_path, reference):
    if reference:
        path = write_sh(tmp_path / "g.h5", gm=GM, r0=R0, tide_system="tide_free", citation="synthetic")
    else:
        # A units attribute written as a length-1 array of bytes, and csphase -1
        path = write_sh(tmp_path / "f.h5", sigma=(), units=np.array([b"m"]), csphase=-1)
    sh = SphericalHarmonics.from_file(path)
    c = sh.coeffs.coeffs
    assert c[0, 0, 0] == 0.0 and c[0, 2, 0] == C20 and c[0, 2, 2] == 2.4e-6 and c[1, 2, 2] == -1.4e-6
    assert sh.coeffs.normalization == "4pi"
    if reference:
        assert isinstance(sh.coeffs, pysh.SHGravCoeffs)
        assert sh.coeffs.gm == GM and sh.coeffs.r0 == R0 and sh.coeffs.csphase == 1
        assert sh.coeffs.errors is not None
        assert (sh.units, sh.tide_system, sh.citation) == ("1", "tide_free", "synthetic")
    else:
        assert isinstance(sh.coeffs, pysh.SHCoeffs) and sh.coeffs.csphase == -1
        assert (sh.units, sh.tide_system, sh.citation) == ("m", None, None)


@pytest.mark.parametrize("kwargs, match", [
    ({"gm": GM}, "GM and r0 must be given together"),
    ({"sigma": ("C",)}, "sigma_C and sigma_S must be given together"),
    ({"arrays": ("S",)}, "'C' is missing"),
    ({"csphase": 1.5}, "csphase must be the integer 1 or -1"),
    ({"normalisation": "ortho"}, "normalisation"),
], ids=["gm_without_r0", "sigma_c_without_sigma_s", "missing_c", "csphase_1.5", "normalisation"])
def test_from_file_errors(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        SphericalHarmonics.from_file(write_sh(tmp_path / "g.h5", **kwargs))


def series_by_scipy(c, csphase, lon, lat):
    """The 4pi-normalised real series, evaluated with scipy's associated Legendre functions."""
    x = np.sin(np.radians(lat))
    lon = np.radians(lon)
    total = np.zeros_like(x)
    for degree in range(c.shape[1]):
        for order in range(degree + 1):
            norm = np.sqrt((2 - (order == 0)) * (2 * degree + 1) * factorial(degree - order) / factorial(degree + order))
            # lpmv includes the Condon-Shortley phase (-1)^m
            p = lpmv(order, degree, x) * (-1) ** order * (1 if csphase == 1 else (-1) ** order)
            total += norm * p * (c[0, degree, order] * np.cos(order * lon) + c[1, degree, order] * np.sin(order * lon))
    return total


def test_at():
    rng = np.random.default_rng(1)
    lmax = 6
    c = rng.normal(size=(2, lmax + 1, lmax + 1))
    for degree in range(lmax + 1):
        c[:, degree, degree + 1:] = 0.0
    c[1, :, 0] = 0.0
    lat = np.array([-90.0, -33.3, 0.0, 10.0, 57.0, 90.0])
    lon = np.array([0.0, 50.0, -120.0, 200.0, 359.0, 12.0])
    for csphase in (1, -1):
        expected = series_by_scipy(c, csphase, lon, lat)
        for coeffs in (pysh.SHCoeffs.from_array(c, csphase=csphase),
                       pysh.SHGravCoeffs.from_array(c, gm=GM, r0=R0, csphase=csphase, set_degree0=False)):
            sh = SphericalHarmonics(coeffs, units="1")
            for radius in (1.0, 6.371e6):
                np.testing.assert_allclose(sh.at(radius * lonlat_to_unit(lon, lat)), expected, rtol=0, atol=1e-12)


@pytest.fixture
def figure_table(monkeypatch):
    table = {"Test": {"J2": J2, "J4": -2.0e-6, "GM": GM, "r0": R0, "citation": "test", "doi": "10.0/x"},
             "TestNoJ4": {"J2": J2, "J4": None, "GM": GM, "r0": R0, "citation": "test", "doi": None}}
    monkeypatch.setattr(harmonics, "HYDROSTATIC_FIGURES", table)
    return table


def test_from_hydrostatic_figure(figure_table):
    fig = SphericalHarmonics.from_hydrostatic_figure("Test")
    assert isinstance(fig.coeffs, pysh.SHGravCoeffs)
    assert fig.coeffs.gm == GM and fig.coeffs.r0 == R0 and fig.coeffs.lmax == 4
    c = fig.coeffs.coeffs.copy()
    np.testing.assert_allclose(c[0, 2, 0], -J2 / np.sqrt(5), rtol=1e-15)
    np.testing.assert_allclose(c[0, 4, 0], 2.0e-6 / 3, rtol=1e-15)
    assert c[0, 0, 0] == 1.0
    c[0, [0, 2, 4], 0] = 0
    assert not c.any()
    assert (fig.units, fig.tide_system, fig.citation) == ("1", None, "test, doi:10.0/x")
    assert SphericalHarmonics.from_hydrostatic_figure("TestNoJ4").coeffs.lmax == 2
    with pytest.raises(ValueError, match="Unknown hydrostatic figure"):
        SphericalHarmonics.from_hydrostatic_figure("NoSuchFigure")


def test_correction_workflow(figure_table):
    """The correction of the design, with synthetic numbers: C20 of the geoid height is -32.59 m."""
    c = np.zeros((2, 21, 21))
    c[0, 0, 0] = 1.0
    c[0, 2, 0] = C20
    obs = SphericalHarmonics(pysh.SHGravCoeffs.from_array(c, gm=GM, r0=R0), units="1")
    hyd = SphericalHarmonics.from_hydrostatic_figure("TestNoJ4")

    g = obs.coeffs.pad(20)
    d = g - hyd.coeffs.change_ref(gm=g.gm, r0=g.r0, lmax=20)
    d.set_coeffs(0, [0, 1, 1], [0, 0, 1])
    # Bruns: geoid height N_lm = r0 C_lm, to first order.
    geoid = SphericalHarmonics(pysh.SHCoeffs.from_array(d.coeffs * d.r0), units="m")
    np.testing.assert_allclose(geoid.coeffs.coeffs[0, 2, 0], -32.59, rtol=0, atol=0.01)


def test_missing_pyshtools(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyshtools", None)
    with pytest.raises(ImportError, match=r"pip install gdrift\[sh\]"):
        SphericalHarmonics(None, units="1")
