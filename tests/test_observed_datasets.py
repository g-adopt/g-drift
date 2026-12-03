"""Tests for the observed datasets: EGM2008 and the residual depths of Holdt et al. (2022) and Dunn et al. (2026).

Covers:
- the .gfc parser and the checks of scripts/convert_icgem_gfc.py, on short
  synthetic files (no network),
- the released files. Before the upload (no etag in the manifest), a test
  is skipped if the file is not in the cache. After the upload, a file that
  cannot be fetched fails the test.

``scripts/`` is not a package and pytest runs with ``--import-mode=importlib``,
so the conversion scripts are loaded from their paths.
"""

import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

import gdrift
from gdrift.datasetnames import DATASET_REGISTRY, DatasetType, UtilityClass, _load_manifest
from gdrift.io import fetch_dataset

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load_script(name):
    """Import scripts/<name>.py as a module and return it."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gfc = _load_script("convert_icgem_gfc")
rt = _load_script("convert_residual_topography")


# ── .gfc parser, synthetic files ────────────────────────────────────────────

HEADER = """comment line before the header
begin_of_head ====
product_type   gravity_field
modelname      TEST
earth_gravity_constant 0.3986004415E+15
radius         0.63781363E+07
max_degree     3
errors         calibrated
norm           fully_normalized
tide_system    tide_free
key  L  M  C  S  sigma_C  sigma_S
end_of_head ====
"""
LINES = {
    (0, 0): "gfc 0 0 1.0d0 0.0d0 0.0d0 0.0d0",
    (2, 0): "gfc 2 0 -0.484165e-03 0.0 1.0e-11 0.0",
    (2, 1): "gfc 2 1 1.0e-10 2.0e-10 1.0e-11 1.0e-11",
    (2, 2): "gfc 2 2 2.4e-06 -1.4e-06 1.0e-11 1.0e-11",
    (3, 0): "gfc 3 0 9.5e-07 0.0 1.0e-11 0.0",
    (3, 1): "gfc 3 1 2.0e-06 2.5e-07 1.0e-11 1.0e-11",
    (3, 2): "gfc 3 2 9.0e-07 -6.2e-07 1.0e-11 1.0e-11",
    (3, 3): "gfc 3 3 7.2e-07 1.4e-06 1.0e-11 1.0e-11",
}
DEGREE_1 = ["gfc 1 0 0.0 0.0 0.0 0.0", "gfc 1 1 0.0 0.0 0.0 0.0"]
# Layout of the header of EGM2008.gfc: free text above the header, no
# begin_of_head, and a "url" line inside the header
HEADER_NO_BEGIN = ("Pavlis, N.K., et al.: EGM2008, free text\n"
                   + HEADER.split("begin_of_head ====\n")[1].replace("key ", "url http://example.org\nkey "))


def _gfc(header=HEADER, lines=None, extra=()):
    """Return the lines of a synthetic .gfc file of degree 3."""
    lines = list(LINES.values()) if lines is None else lines
    return (header + "\n".join(list(lines) + list(extra)) + "\n").splitlines(keepends=True)


@pytest.mark.parametrize("text, lmax, error", [
    (_gfc(), 3, None),
    (_gfc(extra=DEGREE_1 + ["gfc 4 4 1.0 1.0 0.0 0.0", "a comment line"]), 3, None),
    (_gfc(extra=["gfc 1 0 1.0e-9 0.0 0.0 0.0", "gfc 1 1 0.0 0.0 0.0 0.0"]), 3, "C10, C11 and S11 must be zero"),
    (_gfc(extra=DEGREE_1[:1]), 3, "missing or repeated, the first \\(1, 1\\)"),
    (_gfc(extra=[LINES[(3, 2)]]), 3, "missing or repeated, the first \\(3, 2\\)"),
    (_gfc(lines=[v for k, v in LINES.items() if k != (2, 2)]), 3, "the first \\(2, 2\\)"),
    (_gfc(header=HEADER.replace("fully_normalized", "unnormalized")), 3, "norm must be fully_normalized"),
    (_gfc(header=HEADER.replace("norm           fully_normalized\n", "")), 3, None),
    (_gfc(lines=[LINES[(0, 0)].replace("1.0d0", "0.9"), *list(LINES.values())[1:]]), 3, "C00 must be 1"),
    (_gfc(lines=[LINES[(0, 0)], LINES[(2, 0)].replace("-0.484165", "-0.4842"), *list(LINES.values())[2:]]),
     3, "C20"),
    (_gfc(), 4, "below the kept degree 4"),
    (_gfc(extra=["gfct 2 0 1.0 0.0 0.0 0.0 20000101.0000 20010101.0000"]), 3, "time-variable"),
    (HEADER.replace("end_of_head ====\n", "").splitlines(keepends=True), 3, "no end_of_head"),
    (_gfc(header="radius 1.0\n" + HEADER), 3, None),
    (_gfc(header=HEADER_NO_BEGIN), 3, None),
    (_gfc(header="radius of the sphere, free text\n" + HEADER_NO_BEGIN), 3, "radius appears twice"),
], ids=["degree_1_absent", "degree_1_present_and_higher_degree", "degree_1_nonzero", "degree_1_half",
        "repeated", "missing", "unnormalized", "norm_default", "c00", "c20", "lmax_above_source",
        "time_variable", "no_end_of_head", "keyword_before_begin_of_head", "no_begin_of_head",
        "keyword_in_free_text"])
def test_parse_and_check_gfc(text, lmax, error):
    """The parser keeps degrees 0 to lmax as written; the checks refuse what the module docstring lists."""
    def run():
        header, coeffs, count = gfc.parse_gfc(text, lmax)
        return header, coeffs, gfc.check_model(header, coeffs, count, lmax, -4.84165e-4, 1e-9)

    if error is not None:
        with pytest.raises(ValueError, match=error):
            run()
        return
    header, coeffs, degree_1_absent = run()
    assert degree_1_absent == ("gfc 1 0" not in "".join(text))
    assert header["modelname"] == "TEST" and float(header["radius"]) == 6378136.3 and "url" not in header
    assert set(coeffs) == {"C", "S", "sigma_C", "sigma_S"}
    assert coeffs["C"].shape == (4, 4)
    # The Fortran exponent of C00 and the order of C and S
    assert coeffs["C"][0, 0] == 1.0 and coeffs["C"][2, 0] == -0.484165e-03
    assert coeffs["C"][3, 1] == 2.0e-06 and coeffs["S"][3, 1] == 2.5e-07 and coeffs["sigma_S"][2, 1] == 1.0e-11
    assert np.all(coeffs["C"][np.triu_indices(4, 1)] == 0) and np.all(coeffs["C"][1] == 0)


# ── Released files, only if they are in the cache or on the server ──────────

def _released(name):
    """Return the local path of a released file.

    Before the upload (no etag in the manifest), skip if the file cannot be
    fetched, that is, if it is not in the cache. After the upload, a fetch
    error fails the test.
    """
    entry = next(d for d in _load_manifest()["datasets"] if d["name"] == name)
    if entry.get("etag"):
        return fetch_dataset(name)
    try:
        return fetch_dataset(name)
    except (RuntimeError, OSError) as err:
        pytest.skip(f"{name} is not uploaded yet and not in the cache: {err}")


def test_released_egm2008():
    """EGM2008 loads as gravity coefficients to degree 360 with the values of the source file."""
    model = gfc.MODELS["EGM2008"]
    name = model["dataset_name"]
    ds = DATASET_REGISTRY.get_dataset(name)
    assert ds.dataset_type == DatasetType.GRAVITY_MODEL and ds.utility == UtilityClass.SPHERICAL_HARMONICS
    assert ds.layout == "spherical_harmonics" and ds.doi == model["doi"]
    _released(name)
    pysh = pytest.importorskip("pyshtools")

    sh = gdrift.load(name)
    c = sh.coeffs
    assert type(sh) is gdrift.SphericalHarmonics
    assert c.lmax == 360 and c.normalization == "4pi" and c.csphase == 1
    assert c.gm == 3.986004415e14 and c.r0 == 6378136.3
    assert sh.units == "1" and sh.tide_system == "tide_free" and sh.citation == model["citation"]
    # Values of the lines "gfc 0 0", "gfc 2 0", "gfc 3 1" and "gfc 360 360" of EGM2008.gfc
    assert c.coeffs[0, 0, 0] == 1.0 and np.all(c.coeffs[:, 1] == 0)
    assert c.coeffs[0, 2, 0] == -0.484165143790815e-03 and c.errors[0, 2, 0] == 0.7481239490e-11
    assert c.coeffs[0, 3, 1] == 0.203046201047864e-05 and c.coeffs[1, 3, 1] == 0.248200415856872e-06
    assert c.coeffs[0, 360, 360] == 0.200046056782130e-10 and c.coeffs[1, 360, 360] == -0.958653755280305e-10

    # Phase convention: with csphase 1, the geoid (degrees 2 to 120, WGS84 J2
    # and J4 removed, first-order N = r0 times the sum) has the Indian Ocean
    # low near 4.5N 79E (about -106 m) and the New Guinea high near 4.5S 150E
    # (about +84 m). With csphase -1 both are within 15 m of zero.
    d = c.pad(120).coeffs.copy()
    d[:, :2] = 0.0
    d[0, 2, 0] += 1.08262982131e-3 / np.sqrt(5.0)
    d[0, 4, 0] += -2.37091120053e-6 / 3.0
    geoid = gdrift.SphericalHarmonics(pysh.SHCoeffs.from_array(d * c.r0, normalization="4pi", csphase=1), units="m")
    lat, lon = np.radians([4.5, -4.5]), np.radians([79.0, 150.0])
    low, high = geoid.at(np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]))
    assert low < -90.0 and high > 70.0

    with h5py.File(fetch_dataset(name)) as f:
        attrs = dict(f.attrs)
    assert attrs["source_sha256"] == model["source_sha256"] and attrs["max_degree_source"] == 2190
    assert attrs["degree_1"].startswith("absent in the source file")


# Expected number of points of each kind, and one row of each source file:
# (index in the dataset, lon, lat, value, lower, upper, kind) in degrees and m
RESIDUAL = {
    "Holdt2022": dict(
        counts={"crust_corrected": 1312, "upper_limit": 4464, "lower_limit": 5098},
        rows=[(0, -62.115, 69.613, 51.0, -341.0, 443.0, 0),        # first line of the circles file
              (1312, -18.4, 69.979, 1082.0, 797.0, 1367.0, 1),     # first line of the down triangles
              (5776, -3.69, 69.752, 758.0, 535.0, 981.0, 2)],      # first line of the up triangles
        extra={}, datum="Eq. 1"),
    "Dunn2026": dict(
        counts={"crust_corrected": 142, "upper_limit": 982, "lower_limit": 980},
        # Row 42: Maximum (642.488 m) is below Minimum (1007.01 m) in the source
        rows=[(0, -158.1802826, -72.62088013, 392.115, 326.758, 457.471, 1),
              (42, -132.0, -71.71159363, 794.255, 642.488, 1007.01, 1),
              (196, -104.8084946, -68.84645081, -29.0396, np.nan, np.nan, 2)],
        extra={"age": (0, 65.60004425)}, datum="Holdt et al. (2025"),
}


@pytest.mark.parametrize("key", sorted(RESIDUAL))
def test_released_residual_topography(key):
    """The residual depths load with the counts, kinds, units, bounds and values of the source."""
    expected = RESIDUAL[key]
    name = rt.SOURCES[key]["dataset_name"]
    ds = DATASET_REGISTRY.get_dataset(name)
    assert ds.dataset_type == DatasetType.RESIDUAL_TOPOGRAPHY and ds.utility == UtilityClass.POINT_OBSERVATIONS
    assert ds.layout == "points" and ds.doi == rt.SOURCES[key]["doi"]
    path = _released(name)

    obs = gdrift.load(name)
    assert type(obs) is gdrift.PointObservations
    assert obs.loading == "water" and obs.units == "m" and expected["datum"] in obs.datum
    assert obs.kind_names == rt.KIND_NAMES
    assert {n: len(obs.select(n)) for n in obs.kind_names.values()} == expected["counts"]
    assert len(obs) == sum(expected["counts"].values())
    assert obs.columns == ["lon", "lat", "value", "lower", "upper", "kind", *expected["extra"]]

    assert np.isfinite(obs.value).all() and np.all(np.isfinite(obs.upper) == np.isfinite(obs.lower))
    for i, lon, lat, value, lower, upper, kind in expected["rows"]:
        np.testing.assert_allclose([obs.lon[i], obs.lat[i]], [lon, lat], rtol=0, atol=1e-9)
        np.testing.assert_allclose([obs.value[i], obs.lower[i], obs.upper[i]], [value, lower, upper],
                                   rtol=0, atol=1e-6)
        assert obs.kind[i] == kind
    for column, (i, value) in expected["extra"].items():
        assert obs[column][i] == value

    # The file holds the attributes that the script writes, and the units of each array
    attrs = rt.file_attributes(key)
    for k, v in attrs.items():
        if k not in ("kind_names", "loading", "datum", "units"):
            assert obs.metadata[k] == v, k
    assert json.loads(obs.metadata["source_sha256"]) == {n: s["sha256"] for n, s in rt.SOURCES[key]["files"].items()}
    with h5py.File(path) as f:
        units = {n: f[n].attrs.get("units") for n in f if n != "kind"}
    assert units == {"lon": "degrees", "lat": "degrees", "value": "m", "lower": "m", "upper": "m",
                     **{c: rt.EXTRA_UNITS[c] for c in expected["extra"]}}
