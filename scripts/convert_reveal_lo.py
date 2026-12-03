#!/usr/bin/env python3
"""Convert the RevealLO seismic model to a gdrift dataset.

RevealLO (Schiller, Keating, Afanasiev, Marty and Fichtner, 2026,
doi:10.5281/zenodo.23646069) updates the REVEAL global full-waveform
inversion model (Thrastarson et al., 2024, the gdrift dataset
3d_seismic_REVEAL) with long-period minor- and major-arc surface waves and
multi-orbit body waves, at a shortest period of 33 s. The dataset has the
fields of 3d_seismic_REVEAL: vsv, vsh, vpv and the density rho.

This script uses the resampling, the checks and the file writer of
scripts/convert_glad_m35.py, as scripts/convert_glad_m25.py does, so that
the dataset is built in the same way as the two GLAD datasets. Only the
reading of the source, the mapping of the depths and the metadata are
specific to RevealLO.

Source file
-----------
The Zenodo record has the model in two forms: the simulation mesh of the
spectral-element solver (Reveal_33s_with_LO.h5, 23 GB) and the model
sampled on a regular grid (Reveal_33s_with_LO_nan_filled.nc, 5.3 GB,
NetCDF4, which h5py reads as HDF5). The script reads the regular grid. It
pins the sha256 of the file (SOURCE_SHA256) and refuses any other file. The
file has:

- the fields VSV, VSH, VPV in m/s and RHO in kg/m^3, float64, with the
  dimensions (latitude, longitude, depth),
- 361 latitudes from -90 to 90 and 721 longitudes from 0 to 360, every
  0.5 degree,
- 638 depths from 0 to 6370 km every 10 km, given in metres. The grid goes
  through the core.

The file has no vph and no eta (the mesh has them), so the dataset has no
isotropic vs or vp, as 3d_seismic_REVEAL.

Ellipticity of the mesh
-----------------------
The mesh of the model is ellipsoidal, and a grid depth is 6371 km minus
the radius of the node in the mesh. The latitudes of the grid are
geocentric. The mesh maps the sphere of radius r of the 1-D model to the
ellipsoid of revolution with flattening eps(r) and the same volume: the
equatorial radius is r (1 - eps)^(-1/3) and the polar radius is
r (1 - eps)^(2/3). To first order in eps the mesh radius is

    r_mesh = r (1 - (2/3) eps(r) P2(sin lat)),   P2(x) = (3 x^2 - 1) / 2,

so the mean radius of each level surface is r. eps(r) is the flattening
of the level surfaces of a hydrostatic Earth, from Clairaut's equation for
the density of PREM, scaled to the WGS84 flattening at the surface. eps is
1/298.26 at the surface, 1/317 at 670 km and 1/390.5 at the CMB.

The free version of the Salvus mesher (salvus_mesh_lite) shows only the
profile: `compute_ellipticity` in models_1D.py integrates Clairaut's
equation and scales the result to ELLIPSOIDS["WGS84"]. Its
`add_ellipticity`, which moves the mesh nodes, raises "not included in the
free SalvusMesh version". The volume-preserving ellipsoid therefore rests
only on the fit to the mesh nodes below. The evidence, from the data:

- The mesh file stores, for each node, its Cartesian position and its
  radius in the 1-D model (`z_node_1D`, a fraction of 6371 km). In a
  sample of 2.16 million nodes at all latitudes, read from the file with
  HTTP range requests, the mesh radius differs from the ellipsoid above
  by at most 4 m rms and 20 m at a node, and from the first-order form by
  up to 18 m rms and 30 m at a node. An independent sample of 64,800 nodes
  differs from the ellipsoid by 0.7 to 4.6 m rms.
  The pole-to-equator difference of the mesh radius at r = 3480 km is
  8.8 km, as predicted. A hydrostatic surface flattening (1/299.95 for
  PREM) instead of WGS84 fits three times worse.
- VSV of the grid at a mesh node agrees with VSV of the mesh to 0.4 m/s
  (rms, 3600-5000 km radius) when the grid depth is 6371 km minus the
  mesh radius and the grid latitude is geocentric. With 6371 km minus the
  1-D radius the rms is 2.3 m/s, and with geodetic latitudes 1.9 m/s.
- At the grid depth 2890 km, VSV is a core value for |latitude| <= 28
  degrees and a mantle value for |latitude| >= 28.5 degrees. The level
  surface of the PREM CMB (3480 km) is at the grid depth 2890 km at
  |latitude| = 28.03 degrees (`predicted_core_latitude`).
- The file name says that nodes outside the mesh were filled
  ("nan_filled"), with the value of the node below. The mesh surface
  without topography is 14.2 km below 6371 km at the poles and 7.1 km
  above it at the equator. At the poles the grid layers at 0 and 10 km are
  copies of the layer at 20 km. Within 10 degrees of the equator no layer
  is a copy. In between, the copied layers follow the predicted surface
  and the bathymetry of the mesh.

The ocean of PREM changes eps by less than 1e-6 of its value, so the
density of gdrift's PREM, which has the ocean, is used as it is.

Depths
------
gdrift puts a value at the radius 6371 km minus its depth. The output
depth d is the level surface of the sphere of radius r = 6371 km - d. At
each source latitude, the script interpolates linearly in depth between
the two source layers that bracket the source depth of that level
surface, 6371 km - r_mesh (`mesh_depth`, `level_surface_weights`,
`to_level_surfaces`). The lateral resampling follows (see "Resampling").
A structure that follows a level surface of the mesh, such as the
core-mantle boundary, is thus at one depth in gdrift. The source depth of
a level surface is up to 14 km deeper than d at the poles and up to 7 km
shallower at the equator.

The output depths are 0 to MAX_DEPTH_KM = 2880 km, every 10 km (289
depths). No level surface down to 2880 km uses a source node in the core
(VSV below CORE_VSV), and the level surface at 2890 km uses one at most
latitudes, which the script checks. Near the equator (|latitude| <= 35
degrees) the level surface at 0 km is above the first source depth, and
the script uses the first source layer there. At 0 and 10 km, the values
come in part from source nodes outside the mesh, which hold the value of
the node below them (54% and 21% of the area). From 20 km down every
value comes from nodes inside the mesh. The script prints these numbers.

Longitudes
----------
The source longitudes go from 0 to 360 degrees, and the resampling of
GLAD-M35 takes a grid from -180 to 180 degrees. The script reorders the
columns: the source columns from 180 to 359.5 degrees become -180 to -0.5,
and the columns from 0 to 180 degrees follow. The source column at 360
degrees is left out. It equals the column at 0 degrees to better than
SEAM_TOLERANCE (the largest difference is about 5e-10 m/s), which the script
checks. The -180 and +180 columns of the reordered grid are both the source
column at 180 degrees, so there is no step at the date line.

Output
------
One flat HDF5 file in the layout of the other gdrift seismic models:

- `coordinates`: (N, 3) Cartesian positions in metres, on the 65,341-point
  Fibonacci lattice of the other seismic models, repeated on each of the 289
  kept depths, shallowest layer first.
- `rho` in kg/m^3, and `vpv`, `vsh`, `vsv` in m/s.

The storage is that of GLAD-M35 (`write_file`): float32 fields, float64
coordinates, gzip level 4 after the shuffle filter, one chunk per depth
layer. The sha256 of the output is reproducible only with the same h5py,
HDF5 and zlib (see the docstring of scripts/convert_glad_m35.py).

Resampling
----------
Bilinear interpolation in (latitude, longitude) on each output depth of
the level surfaces (see "Depths"), with the function of GLAD-M35
(`resample`).
The 0.5 degree source has 55 km between nodes at the equator, and the
output lattice has about 88 km between points. The lattice samples the
source and does not average it, so lateral detail shorter than about 180 km
is not represented correctly. `resample` converts the fields named in its
SPEED_FIELDS from km/s to m/s. The source speeds are in m/s, so
`read_source` returns them in km/s.

The existing 3d_seismic_REVEAL dataset was resampled from another REVEAL
file with a Wendland kernel (scripts/convert_reveal_wendland.py), so the two
REVEAL datasets are not resampled by the same method.

Usage
-----
    python scripts/convert_reveal_lo.py                    # download, convert, check, report
    python scripts/convert_reveal_lo.py --source FILE.nc   # use a local copy of the Zenodo file
    python scripts/convert_reveal_lo.py --output OUT.h5    # also save the file, without the manifest
    python scripts/convert_reveal_lo.py --write            # also write the files and the manifest

With --write, the file is saved twice: as gdrift/data-sia/<dataset name>.h5
(the input of scripts/upload_to_s3.py) and as gdrift/data/<sha256>.h5 (where
the loader finds it before the upload). The manifest gets a new entry, or an
updated one, with the sha256, the file name and `etag: null` until the upload.
See docs/dataset-releases.md.
"""
import argparse
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import h5py
import numpy as np

# Reuse the package functions, so that the sha256 is computed exactly as in
# the loader, and the GLAD-M35 script, so that this dataset is resampled,
# checked and written by the same code as the GLAD datasets.
SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SCRIPTS))
from gdrift.constants import R_earth  # noqa: E402
from gdrift.io import file_hash  # noqa: E402
from gdrift.profile import PreliminaryRefEarthModel  # noqa: E402
import convert_glad_m35 as m35  # noqa: E402

DATA_SIA_DIR = REPO / "gdrift" / "data-sia"
DATA_DIR = REPO / "gdrift" / "data"

DATASET_NAME = "3d_seismic_RevealLO"

SOURCE_FILE = "Reveal_33s_with_LO_nan_filled.nc"
SOURCE_URL = f"https://zenodo.org/api/records/23646069/files/{SOURCE_FILE}/content"
# sha256 of the Zenodo file (record 23646069, checked on 2026-11-16). Its
# md5, as listed by Zenodo, is bc359fa768efb80da094328cc74ca8c1.
SOURCE_SHA256 = "6d63a429d53a5d120eacb07e1951e9c5b0923b4d1e10e0ca51813c392f582924"

# Names of the fields in the source and in the output. The output names and
# their order are those of 3d_seismic_REVEAL.
SOURCE_NAMES = {"rho": "RHO", "vpv": "VPV", "vsh": "VSH", "vsv": "VSV"}
OUTPUT_FIELDS = ("rho", "vpv", "vsh", "vsv")
SPEED_FIELDS = ("vpv", "vsh", "vsv")

# m35.resample converts from km/s to m/s the fields named in m35.SPEED_FIELDS.
# The RevealLO speeds must be among them, and the density must not.
assert set(SPEED_FIELDS) <= set(m35.SPEED_FIELDS) and "rho" not in m35.SPEED_FIELDS

# Deepest depth of the output, and of the source without a core value, in
# km (see "Depths")
MAX_DEPTH_KM = 2880.0
# Deepest source depth that is read, in km: the level surface of the output
# depth MAX_DEPTH_KM + 10 km reaches 2896 km in the source at the poles
SOURCE_MAX_DEPTH_KM = 2900.0
# A VSV below this value, in m/s, is a value of the outer core. The slowest
# kept VSV is 2311 m/s, and the core values at 2890 km are below 200 m/s.
CORE_VSV = 1000.0

# Flattening of the mesh surface: WGS84, the default of the Salvus mesher
# (ELLIPSOIDS["WGS84"] in models_1D.py of salvus_mesh_lite). The mesh
# nodes confirm it (see "Ellipticity of the mesh").
SURFACE_FLATTENING = 1.0 / 298.257223563
PREM = PreliminaryRefEarthModel()
# Radius of the core-mantle boundary of PREM in km, the CMB of the mesh
PREM_CMB_RADIUS_KM = 3480.0

# Latitude band where the layer below MAX_DEPTH_KM is in the core: it is in
# the core at every node with |latitude| <= CORE_LAT_MAX and in the mantle at
# every node with |latitude| >= MANTLE_LAT_MIN, in degrees. Written into the
# docstring and the `note` attribute; main() checks them.
CORE_LAT_MAX = 28.0
MANTLE_LAT_MIN = 28.5

# Largest allowed difference, in m/s and kg/m^3, between the source columns
# at 0 and 360 degrees, of which the script keeps only the first.
SEAM_TOLERANCE = 1e-6

# Plausible ranges of the kept source fields, in m/s for the speeds and
# kg/m^3 for the density. The lower bounds refuse a speed in km/s.
RANGES = {"vsv": (2000.0, 8000.0), "vsh": (2000.0, 8000.0), "vpv": (4000.0, 14500.0),
          "rho": (2000.0, 6000.0)}

AUTHORS = "Schiller, C. J., Keating, S., Afanasiev, M., Marty, P., & Fichtner, A."
TITLE = ("RevealLO: A Model Update to the REVEAL Global Full-Waveform Inversion Model with "
         "Long-Period Minor- and Major-Arc Surface-Wave and Multi-Orbit Body Wave Data")
CITATION = f"{AUTHORS} (2026). {TITLE} [Data set]. Zenodo."
# Citation in the manifest, in the style of most other entries
SOURCE = f"Schiller, C. J., et al. '{TITLE}.' Zenodo (2026)."
DOI = "10.5281/zenodo.23646069"

DESCRIPTION = (
    "RevealLO global full-waveform inversion model, an update of REVEAL with long-period minor- "
    "and major-arc surface waves and multi-orbit body waves (33 s), with the fields of REVEAL: "
    "vsv, vsh, vpv and density. From the 0.5 degree grid of the Zenodo record "
    "(doi:10.5281/zenodo.23646069), 289 depths every 10 km from 0 to 2880 km. The source depths "
    "are 6371 km minus the radius of each node in the ellipsoidal Salvus mesh of the model. The "
    "converter maps each depth d to the level surface of the sphere of radius 6371 km - d "
    "(flattening from Clairaut's equation for PREM, scaled to WGS84 at the surface), so the "
    "core-mantle boundary and the discontinuities are at one depth at all latitudes. The top "
    "layers are limited: at 0 km about 19% of the points equal the 10 km values (nodes outside the "
    "mesh), and within 35 degrees of the equator the 0 km value comes from up to 7 km deeper, "
    "because the grid stops at 6371 km radius. The source has no vph and no eta, so there is no "
    "vs or vp."
)


def prem_density(radius_m):
    """Return the density of PREM in kg/m^3 at `radius_m`."""
    depth = np.clip(R_earth - np.asarray(radius_m, dtype=float), 0.0, R_earth)
    return np.asarray(PREM.get_profile("density").at_depth(depth), dtype=float)


def clairaut_ellipticity(density=prem_density, surface_value=SURFACE_FLATTENING, n=6371):
    """Return the ellipticity of the level surfaces of a hydrostatic Earth as a function of radius.

    Integrates Clairaut's equation (Dahlen and Tromp, 1998, eq. 14.19),

        r^2 eps'' + 6 (rho / rhobar) r eps' + 6 (rho / rhobar - 1) eps = 0,

    with rhobar(r) the mean density inside r, from the centre outwards with
    eps(0) = 1 and eps'(0) = 0 (fourth-order Runge-Kutta, density constant
    in each step). The solution is proportional to eps(0), so it is scaled
    to `surface_value` at R_earth, as the Salvus mesher does.

    Parameters
    ----------
    density : callable
        Density in kg/m^3 as a function of radius in m.
    surface_value : float
        Ellipticity (flattening) at R_earth.
    n : int
        Number of integration steps from the centre to R_earth.

    Returns
    -------
    radius_m : numpy.ndarray, shape (n + 1,)
        Radii from 0 to R_earth in m, increasing.
    eps : numpy.ndarray, shape (n + 1,)
        Ellipticity at each radius.
    """
    radius_m = np.linspace(0.0, R_earth, n + 1)
    h = radius_m[1]
    rho = density(0.5 * (radius_m[1:] + radius_m[:-1]))
    # Mass inside each radius, exact for the piecewise-constant density
    mass = np.concatenate([[0.0], np.cumsum(4.0 / 3.0 * np.pi * rho * np.diff(radius_m ** 3))])

    def rhs(r, y, rho_i, mass_r):
        q = rho_i / (mass_r / (4.0 / 3.0 * np.pi * r ** 3))
        return np.array([y[1], -(6.0 * q * r * y[1] + 6.0 * (q - 1.0) * y[0]) / r ** 2])

    # Near the centre the density is uniform and eps is constant, so the
    # integration starts at the first step with eps = 1, eps' = 0
    eps = np.ones(n + 1)
    y = np.array([1.0, 0.0])
    for i in range(1, n):
        r = radius_m[i]
        mass_mid = mass[i] + 4.0 / 3.0 * np.pi * rho[i] * ((r + 0.5 * h) ** 3 - r ** 3)
        k1 = rhs(r, y, rho[i], mass[i])
        k2 = rhs(r + 0.5 * h, y + 0.5 * h * k1, rho[i], mass_mid)
        k3 = rhs(r + 0.5 * h, y + 0.5 * h * k2, rho[i], mass_mid)
        k4 = rhs(r + h, y + h * k3, rho[i], mass[i + 1])
        y = y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        eps[i + 1] = y[0]
    return radius_m, eps * (surface_value / eps[-1])


def mesh_depth(depth_km, lat_deg, eps):
    """Return the depth in the source grid of the level surface at a spherical depth and latitude.

    The mesh maps the sphere of radius r to the ellipsoid of revolution with
    flattening eps(r) and the same volume (see "Ellipticity of the mesh").
    The source depth is 6371 km minus the radius of that ellipsoid at the
    geocentric latitude.

    Parameters
    ----------
    depth_km : float or numpy.ndarray
        Spherical depth, R_earth minus the radius r of the sphere, in km.
    lat_deg : float or numpy.ndarray
        Geocentric latitude in degrees.
    eps : float or numpy.ndarray
        Flattening of the level surface, broadcast with the other arguments.

    Returns
    -------
    numpy.ndarray
        Source depth in km.
    """
    radius_km = R_earth / 1e3 - np.asarray(depth_km, dtype=float)
    polar_km = radius_km * (1.0 - eps) ** (2.0 / 3.0)
    cos2 = np.cos(np.radians(lat_deg)) ** 2
    # Radius of the ellipse with polar radius c and flattening eps at the
    # geocentric latitude: c / sqrt(1 - (2 eps - eps^2) cos^2(lat))
    return R_earth / 1e3 - polar_km / np.sqrt(1.0 - (2.0 * eps - eps ** 2) * cos2)


def level_surface_weights(out_depth_km, depth_km, lat, eps_radius_m, eps):
    """Return the source layers and weights that sample each output depth on its level surface.

    For the output depth d and the source row at latitude lat, the level
    surface is at the source depth D = `mesh_depth`(d, lat, eps(R_earth - d)).
    The value there is the linear interpolation in depth between the source
    layers k and k + 1 that bracket D. Where D is above the first source
    depth (near the equator at d = 0), the first source layer is used.

    Parameters
    ----------
    out_depth_km : numpy.ndarray, shape (n_out,)
        Spherical output depths in km.
    depth_km : numpy.ndarray, shape (n_depth,)
        Source depths in km, increasing.
    lat : numpy.ndarray, shape (n_lat,)
        Geocentric latitudes of the source rows in degrees.
    eps_radius_m, eps : numpy.ndarray
        Ellipticity profile, as returned by `clairaut_ellipticity`.

    Returns
    -------
    k : numpy.ndarray of int, shape (n_out, n_lat)
        Index of the upper source layer.
    w : numpy.ndarray, shape (n_out, n_lat)
        Weight of the layer k + 1, in [0, 1].
    above : numpy.ndarray of bool, shape (n_out, n_lat)
        True where D is above the first source depth.
    """
    eps_out = np.interp(R_earth - out_depth_km * 1e3, eps_radius_m, eps)
    d = mesh_depth(out_depth_km[:, None], lat[None, :], eps_out[:, None])
    assert d.max() <= depth_km[-1], f"a level surface reaches {d.max():.1f} km, below the source"
    above = d < depth_km[0]
    d = np.maximum(d, depth_km[0])
    k = np.clip(np.searchsorted(depth_km, d, side="right") - 1, 0, depth_km.size - 2)
    w = (d - depth_km[k]) / (depth_km[k + 1] - depth_km[k])
    return k, w, above


def to_level_surfaces(values, k, w):
    """Interpolate a source field of shape (n_depth, n_lat, n_lon) to the layers of `level_surface_weights`."""
    rows = np.arange(values.shape[1])
    w = w[:, :, None]
    return (1.0 - w) * values[k, rows] + w * values[k + 1, rows]


def predicted_core_latitude(eps_radius_m, eps):
    """Return the |latitude| in degrees where the mesh CMB is at the source depth MAX_DEPTH_KM + 10 km.

    Nearer the equator than this latitude, the source node at that depth is
    in the core. The CMB of the mesh is the level surface of the sphere of
    radius PREM_CMB_RADIUS_KM.
    """
    eps_cmb = np.interp(PREM_CMB_RADIUS_KM * 1e3, eps_radius_m, eps)
    lat = np.linspace(0.0, 90.0, 90001)
    # The source depth of the CMB increases from the equator to the pole
    cmb_depth = mesh_depth(R_earth / 1e3 - PREM_CMB_RADIUS_KM, lat, eps_cmb)
    return float(np.interp(MAX_DEPTH_KM + 10.0, cmb_depth, lat))


def download_source(directory):
    """Download the Zenodo file into `directory` and return its path."""
    path = Path(directory) / SOURCE_FILE
    print(f"Downloading {SOURCE_URL} (5.3 GB)")
    with urllib.request.urlopen(SOURCE_URL, timeout=1800) as response, open(path, "wb") as out:
        shutil.copyfileobj(response, out)
    return path


def to_signed_longitude(lon, values):
    """Reorder a grid with longitudes 0..360 into a grid with longitudes -180..180.

    Parameters
    ----------
    lon : numpy.ndarray, shape (n_lon,)
        Increasing longitudes in degrees, evenly spaced, from 0 to 360 with
        both ends present and 180 among them.
    values : numpy.ndarray, shape (..., n_lon)
        Field values with longitude as the last axis.

    Returns
    -------
    lon_signed : numpy.ndarray, shape (n_lon,)
        Longitudes from -180 to 180 degrees.
    values_signed : numpy.ndarray, shape (..., n_lon)
        The columns in the order of `lon_signed`. The -180 and +180 columns
        are both the source column at 180 degrees; the source column at 360
        degrees is left out (the caller checks that it equals the column at
        0 degrees).
    """
    assert lon[0] == 0.0 and lon[-1] == 360.0, (lon[0], lon[-1])
    half = int(np.flatnonzero(lon == 180.0)[0])
    # Columns 180..359.5 become -180..-0.5; columns 0..180 follow unchanged
    west = np.arange(half, lon.size - 1)
    east = np.arange(0, half + 1)
    order = np.concatenate([west, east])
    lon_signed = np.concatenate([lon[west] - 360.0, lon[east]])
    return lon_signed, values[..., order]


def read_source(path):
    """Read the Zenodo file, check its grid and keep the layers down to SOURCE_MAX_DEPTH_KM.

    Parameters
    ----------
    path : Path
        The Zenodo file. Its sha256 must equal SOURCE_SHA256.

    Returns
    -------
    depth_km : numpy.ndarray, shape (n_depth,)
        The kept source depths in km, from 0 to SOURCE_MAX_DEPTH_KM,
        increasing. The layers below MAX_DEPTH_KM hold core values.
    lat, lon : numpy.ndarray
        Grid axes in degrees, increasing, from -90 to 90 and -180 to 180.
    fields : dict of numpy.ndarray, shape (n_depth, n_lat, n_lon)
        The fields of OUTPUT_FIELDS on the kept depths, as float64. The
        speeds are in km/s (the unit `m35.resample` takes), the density in
        kg/m^3.
    core_layer_vsv : numpy.ndarray, shape (n_lat, n_lon)
        VSV in m/s of the source layer below MAX_DEPTH_KM, on the source
        longitudes 0 to 359.5. `core_latitudes` reads the core band from it.

    Raises
    ------
    RuntimeError
        If the sha256 of the file is not SOURCE_SHA256.
    AssertionError
        If the file does not have the expected dimensions and regular global
        grid, if a value down to MAX_DEPTH_KM is NaN or outside RANGES, if
        the columns at 0 and 360 degrees differ, or if MAX_DEPTH_KM is not
        the deepest source depth without a core value.
    """
    # file_hash returns "sha256:<hex>", the format of the manifest checks
    sha = file_hash(path).split(":", 1)[1]
    if sha != SOURCE_SHA256:
        raise RuntimeError(f"{path} has sha256 {sha}, expected {SOURCE_SHA256}")

    with h5py.File(path, "r") as f:
        depth_m = f["depth"][...].astype(np.float64)
        lat = f["latitude"][...].astype(np.float64)
        lon = f["longitude"][...].astype(np.float64)
        raw = {}
        for name, source_name in SOURCE_NAMES.items():
            dset = f[source_name]
            # The NetCDF dimensions are HDF5 dimension scales. The fields
            # must be (latitude, longitude, depth); the shape alone would
            # not show a swap of two axes of the same length.
            dims = tuple(dset.dims[k][0].name.lstrip("/") for k in range(3))
            assert dims == ("latitude", "longitude", "depth"), (source_name, dims)
            raw[name] = dset[...].astype(np.float64)

    # Depths in m: 0 and then every 10 km, increasing. MAX_DEPTH_KM must be
    # on the grid and must not be the last depth.
    depth_km = depth_m / 1e3
    assert depth_km[0] == 0.0 and np.allclose(np.diff(depth_km), 10.0, rtol=0, atol=1e-9), "depths"
    k_max = int(np.flatnonzero(np.isclose(depth_km, MAX_DEPTH_KM, rtol=0, atol=1e-9))[0])
    k_source = int(np.flatnonzero(np.isclose(depth_km, SOURCE_MAX_DEPTH_KM, rtol=0, atol=1e-9))[0])
    assert k_max < k_source, "no layer below MAX_DEPTH_KM"

    # The bilinear interpolation assumes a regular, increasing grid that
    # covers the whole sphere
    assert np.allclose(np.diff(lat), lat[1] - lat[0]), "latitudes must be evenly spaced"
    assert np.allclose(np.diff(lon), lon[1] - lon[0]), "longitudes must be evenly spaced"
    assert lat[0] == -90.0 and lat[-1] == 90.0, (lat[0], lat[-1])
    for name, values in raw.items():
        assert values.shape == (lat.size, lon.size, depth_km.size), (name, values.shape)

    # The layer below MAX_DEPTH_KM must have a core value, and no kept
    # layer may have one (see "Depths")
    vsv = raw["vsv"]
    assert vsv[:, :, :k_max + 1].min() >= CORE_VSV, f"a layer down to {MAX_DEPTH_KM} km has a core value"
    core_layer_vsv = vsv[:, :-1, k_max + 1].copy()
    assert core_layer_vsv.min() < CORE_VSV, f"the layer below {MAX_DEPTH_KM} km has no core value"

    # Kept layers, with depth as the first axis, as m35.resample takes them
    depth_km = depth_km[:k_source + 1]
    fields = {name: np.ascontiguousarray(np.moveaxis(values[:, :, :k_source + 1], 2, 0))
              for name, values in raw.items()}
    del raw, vsv

    # Values must be finite and plausible for the crust and mantle in m/s
    # and kg/m^3
    for name, (low, high) in RANGES.items():
        values = fields[name]
        assert np.all(np.isfinite(values)), f"{name} contains NaN or inf"
        assert low < values[:k_max + 1].min() and values[:k_max + 1].max() < high, name

    # The column at 360 degrees is left out: it must equal the column at 0
    seam = max(np.abs(v[:, :, 0] - v[:, :, -1]).max() for v in fields.values())
    assert seam < SEAM_TOLERANCE, f"columns at 0 and 360 degrees differ by {seam}"
    print(f"Columns at 0 and 360 degrees differ by up to {seam:.1e}")
    lon, fields = _reorder_longitudes(lon, fields)

    # Report how deep the copied top layers reach (see "Ellipticity of the mesh")
    report_copied_top_layers(depth_km, lat, fields["vsv"])

    # The speeds are in m/s in the source; m35.resample takes km/s
    for name in SPEED_FIELDS:
        fields[name] = fields[name] / 1e3
    print(f"Kept {depth_km.size} source depths from {depth_km[0]:g} to {depth_km[-1]:g} km")
    return depth_km, lat, lon, fields, core_layer_vsv


def _reorder_longitudes(lon, fields):
    """Apply `to_signed_longitude` to every field and return the new axis and fields."""
    out = {}
    for name, values in fields.items():
        lon_signed, out[name] = to_signed_longitude(lon, values)
    return lon_signed, out


def count_copied_top_layers(vsv, top=6):
    """Return the number of leading layers in each column that are copies of the layer below.

    Parameters
    ----------
    vsv : numpy.ndarray, shape (n_depth, n_lat, n_lon)
    top : int
        Number of top layers that are compared.

    Returns
    -------
    numpy.ndarray of int, shape (n_lat, n_lon)
        0 where layer 0 differs from layer 1. The nodes above this count are
        outside the mesh.
    """
    top = min(top, vsv.shape[0] - 1)
    # same[k] is True where layer k equals layer k + 1; the first False along
    # depth ends the run of copies
    same = vsv[:top] == vsv[1:top + 1]
    return np.argmin(np.concatenate([same, np.zeros((1,) + same.shape[1:], bool)]), axis=0)


def report_level_surface_top(out_depth_km, lat, vsv, k, w, above):
    """Print, for the shallow output depths, how many nodes use a source node outside the mesh.

    Parameters
    ----------
    out_depth_km : numpy.ndarray, shape (n_out,)
    lat : numpy.ndarray, shape (n_lat,)
    vsv : numpy.ndarray, shape (n_depth, n_lat, n_lon)
        Source VSV.
    k, w, above
        As returned by `level_surface_weights`.
    """
    n_copies = count_copied_top_layers(vsv)
    layer = np.arange(vsv.shape[0])[:, None, None]
    outside = (layer < n_copies[None]).astype(float)
    # Area weight of each source node; the +180 column repeats -180
    area = np.cos(np.radians(lat))[:, None] * np.ones(vsv.shape[2])
    area[:, -1] = 0.0
    for i, d in enumerate(out_depth_km[:5]):
        uses = to_level_surfaces(outside, k[i:i + 1], w[i:i + 1])[0] > 0
        frac = np.sum(area * uses) / np.sum(area)
        lat_out = np.abs(lat[uses.any(axis=1)])
        where = f", |latitude| {lat_out.min():g} to {lat_out.max():g}" if lat_out.size else ""
        print(f"  output depth {d:4g} km: {100 * frac:5.2f}% of the area uses a node outside the mesh{where}")
    lat_above = np.abs(lat[above[0]])
    if lat_above.size:
        print(f"  output depth {out_depth_km[0]:g} km: the level surface is above the first source depth "
              f"for |latitude| <= {lat_above.max():g}")


def report_copied_top_layers(depth_km, lat, vsv):
    """Print how deep the top layers that are copies of the layer below reach.

    A node outside the mesh holds the value of the node below it, so in
    such a column the top layers are equal. For the equator and the two
    poles, the function prints the deepest layer that equals the layer below
    it, as a check of the ellipsoidal mesh (see the module docstring).

    Parameters
    ----------
    depth_km : numpy.ndarray, shape (n_depth,)
    lat : numpy.ndarray, shape (n_lat,)
    vsv : numpy.ndarray, shape (n_depth, n_lat, n_lon)
    """
    n_copies = count_copied_top_layers(vsv)
    for la in (-90.0, 0.0, 90.0):
        i = int(np.argmin(np.abs(lat - la)))
        k = int(n_copies[i].max())
        if k == 0:
            print(f"  latitude {lat[i]:5.1f}: no top layer is a copy")
        else:
            print(f"  latitude {lat[i]:5.1f}: the layers from 0 to {depth_km[k - 1]:g} km are copies "
                  f"of the layer at {depth_km[k]:g} km at some nodes")


def core_latitudes(lat, core_layer_vsv):
    """Return the latitude band where the layer below MAX_DEPTH_KM is in the core.

    Parameters
    ----------
    lat : numpy.ndarray, shape (n_lat,)
        Latitudes in degrees.
    core_layer_vsv : numpy.ndarray, shape (n_lat, n_lon)
        VSV in m/s of the layer below MAX_DEPTH_KM.

    Returns
    -------
    core_lat_max : float
        Largest |latitude| of a row that is in the core at every node.
    mantle_lat_min : float
        Smallest |latitude| of a row that is in the mantle at every node.

    Raises
    ------
    AssertionError
        If a row has both core and mantle nodes, or if a core row is not
        nearer the equator than every mantle row.
    """
    core = core_layer_vsv < CORE_VSV
    all_core = core.all(axis=1)
    no_core = ~core.any(axis=1)
    assert np.all(all_core | no_core), "a row has core and mantle nodes"
    core_lat_max = float(np.abs(lat[all_core]).max())
    mantle_lat_min = float(np.abs(lat[no_core]).min())
    assert core_lat_max < mantle_lat_min, (core_lat_max, mantle_lat_min)
    return core_lat_max, mantle_lat_min


def map_to_level_surfaces(depth_km, lat, fields):
    """Move the source fields from the mesh radii to the spherical depths of their level surfaces.

    Computes the ellipticity profile, checks that it puts the CMB of the
    mesh where the source shows it, interpolates every field to the output
    depths 0 to MAX_DEPTH_KM (see `level_surface_weights`), checks that no
    output layer uses a core value and that the layer below MAX_DEPTH_KM
    does, checks the ranges and prints the use of nodes outside the mesh.

    Parameters
    ----------
    depth_km, lat, fields
        As returned by `read_source`.

    Returns
    -------
    out_depth_km : numpy.ndarray, shape (n_out,)
        Spherical output depths in km, from 0 to MAX_DEPTH_KM every 10 km.
    fields : dict of numpy.ndarray, shape (n_out, n_lat, n_lon)
        The fields on the output depths, in the units of `fields`.

    Raises
    ------
    AssertionError
        If a check fails.
    """
    eps_radius_m, eps = clairaut_ellipticity()
    lat_cmb = predicted_core_latitude(eps_radius_m, eps)
    print(f"Predicted edge of the core band at {MAX_DEPTH_KM + 10:g} km: |lat| = {lat_cmb:.2f}")
    assert CORE_LAT_MAX <= lat_cmb <= MANTLE_LAT_MIN, lat_cmb

    # Output depths, and one more below them for the check of the core
    out_depth_km = np.arange(0.0, MAX_DEPTH_KM + 10.0 + 1e-9, 10.0)
    k, w, above = level_surface_weights(out_depth_km, depth_km, lat, eps_radius_m, eps)
    core = to_level_surfaces((fields["vsv"] < CORE_VSV / 1e3).astype(float), k, w) > 0
    assert not core[:-1].any(), f"an output layer down to {MAX_DEPTH_KM:g} km uses a core value"
    assert core[-1].any(), f"the output layer at {MAX_DEPTH_KM + 10:g} km uses no core value"
    print(f"Level surfaces: no core value down to {MAX_DEPTH_KM:g} km; the layer at "
          f"{MAX_DEPTH_KM + 10:g} km uses one at {100 * core[-1].mean():.0f}% of the grid nodes")
    report_level_surface_top(out_depth_km, lat, fields["vsv"], k, w, above)

    out_depth_km, k, w = out_depth_km[:-1], k[:-1], w[:-1]
    fields = {name: to_level_surfaces(values, k, w) for name, values in fields.items()}
    for name, (low, high) in RANGES.items():
        # The speeds are in km/s here
        scale = 1e3 if name in SPEED_FIELDS else 1.0
        assert low < scale * fields[name].min() and scale * fields[name].max() < high, name
    return out_depth_km, fields


def file_attributes(n_depth):
    """Return the attributes of the RevealLO file, in the order they are written.

    A separate function, so that the test of the released file can compare
    its attributes with these.

    Parameters
    ----------
    n_depth : int
        Number of depth layers in the file.

    Returns
    -------
    dict
        Attribute names and values.
    """
    return {
        "comment": (
            f"Converted from {SOURCE_FILE} (Zenodo record 23646069). Resampled to Fibonacci "
            f"sphere ({m35.NUM_POINTS_PER_LAYER} points per layer) by bilinear interpolation in "
            f"latitude and longitude and linear interpolation in depth, on the level surfaces of "
            f"the mesh at the {n_depth} depths from 0 to {MAX_DEPTH_KM:g} km. By Sia Ghelichkhan "
            "(siavash.ghelichkhan@anu.edu.au)"
        ),
        "num_depth_levels": np.int64(n_depth),
        "num_points_per_level": np.int64(m35.NUM_POINTS_PER_LAYER),
        "velocity_units": "m/s",
        "density_units": "kg/m3",
        "model_reference": CITATION,
        "doi": DOI,
        "source_file": SOURCE_FILE,
        "source_sha256": SOURCE_SHA256,
        "note": (
            "The source depths are 6371 km minus the radius in the ellipsoidal mesh of the model. "
            "The depth d of this file is the level surface of the sphere of radius r = 6371 km - d: "
            "the ellipsoid of revolution with the same volume and the flattening eps(r), with "
            "equatorial radius r (1 - eps)^(-1/3) and polar radius r (1 - eps)^(2/3) at geocentric "
            "latitudes. eps is from Clairaut's equation for PREM, scaled to the WGS84 flattening "
            f"1/298.257223563 at the surface. At the source depth {MAX_DEPTH_KM + 10:g} km the source is in the core for "
            f"|latitude| <= {CORE_LAT_MAX:g} degrees and in the mantle for |latitude| >= "
            f"{MANTLE_LAT_MIN:g} degrees; the level surface at {MAX_DEPTH_KM + 10:g} km uses core "
            f"values, so the depths below {MAX_DEPTH_KM:g} km are left out. Near the equator the "
            "level surface at 0 km is above the first source depth, where the first source layer "
            "is used. Nodes outside the mesh hold the value of the node below them. The source has "
            "no vph and no eta."
        ),
    }


def build_file(path, coordinates, out, n_depth):
    """Write the HDF5 file of RevealLO with its attributes (see `m35.write_file`)."""
    m35.write_file(path, coordinates, out, file_attributes(n_depth))


def manifest_entry(sha):
    """Return the manifest entry for the new file.

    Parameters
    ----------
    sha : str
        sha256 of the output file (hex digits, without the "sha256:" prefix).

    Returns
    -------
    dict
        Entry for the "datasets" list of datasets.json, with `etag: None`
        until the file is uploaded (docs/dataset-releases.md).
    """
    return {
        "name": DATASET_NAME,
        "filename": f"{sha}.h5",
        "type": "TOMOGRAPHY_MODEL",
        "utility": "SEISMIC_MODEL",
        "source": SOURCE,
        "doi": DOI,
        "year": 2026,
        "fields": list(OUTPUT_FIELDS),
        "description": DESCRIPTION,
        "author": AUTHORS,
        "sha256": sha,
        "metadata_source": "web_search",
        "metadata_complete": True,
        "etag": None,
    }


def main():
    """Read the source, resample it, check it and write the file (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, help=f"Local copy of {SOURCE_FILE}")
    parser.add_argument("--write", action="store_true", help="Write the files and update datasets.json")
    parser.add_argument("--output", type=Path,
                        help="Also save the output file here (no manifest change); the file must not exist")
    args = parser.parse_args()
    # Checked before the conversion, which takes minutes and 15 GB of memory
    if args.output:
        if not args.output.parent.is_dir():
            parser.error(f"--output: the directory {args.output.parent} does not exist")
        if args.output.exists():
            parser.error(f"--output: {args.output} exists; remove it or choose another name")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        source = args.source if args.source else download_source(tmp)
        depth_km, lat, lon, fields, core_layer_vsv = read_source(source)
        print(f"Source: {depth_km.size} depths x {lat.size} lat x {lon.size} lon")

        # The latitudes of the core band are written into the note attribute;
        # a changed source must not leave them wrong
        band = core_latitudes(lat, core_layer_vsv)
        print(f"At {MAX_DEPTH_KM + 10:g} km: core for |lat| <= {band[0]:g}, mantle for |lat| >= {band[1]:g}")
        assert band == (CORE_LAT_MAX, MANTLE_LAT_MIN), band

        out_depth_km, fields = map_to_level_surfaces(depth_km, lat, fields)
        coordinates, out = m35.resample(out_depth_km, lat, lon, fields, output_fields=OUTPUT_FIELDS)
        m35.check_against_source(coordinates, out, out_depth_km, lat, fields)

        path = tmp / "out.h5"
        build_file(path, coordinates, out, out_depth_km.size)
        sha = file_hash(path).split(":", 1)[1]
        print(f"Output: {coordinates.shape[0]} points, {path.stat().st_size / 1e6:.0f} MB, sha256 {sha}")
        if args.output:
            shutil.copyfile(path, args.output)
            print(f"Wrote {args.output}")

        if not args.write:
            print("Dry run: nothing written. Use --write to save the files and update the manifest.")
            return

        DATA_SIA_DIR.mkdir(parents=True, exist_ok=True)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, DATA_SIA_DIR / f"{DATASET_NAME}.h5")
        shutil.copyfile(path, DATA_DIR / f"{sha}.h5")
        m35.update_manifest(manifest_entry(sha))
        print(f"Wrote gdrift/data-sia/{DATASET_NAME}.h5, gdrift/data/{sha}.h5 and the manifest entry")


if __name__ == "__main__":
    main()
