"""Fields on the sphere as spherical harmonic coefficients, through pyshtools.

`SphericalHarmonics` wraps a pyshtools coefficient object and evaluates it at
Cartesian positions with `at`. All operations on the coefficients (change of
reference, arithmetic, conversion to geoid height) are done with pyshtools on
`SphericalHarmonics.coeffs`. gdrift does not check the references of two
fields against each other; pyshtools refuses to combine gravity coefficients
whose normalisation, phase, GM, r0 or lmax differ. Datasets with the layout
"spherical_harmonics" load into this class through `gdrift.load`.

`SphericalHarmonics.from_hydrostatic_figure` builds the zonal coefficients of
a hydrostatic figure of the Earth from the table `HYDROSTATIC_FIGURES`.
Removing it from an observed gravity field is user code; see the docstring
of `from_hydrostatic_figure`.

pyshtools is an optional dependency (``pip install gdrift[sh]``). It is
imported on first use.
"""

import numpy as np

from .io import read_dataset_file, attribute_str

# Hydrostatic figures of the Earth, by name. Each entry holds J2, J4 (or None
# if the source does not give it), the GM in m^3/s^2 and the reference radius
# r0 in m that the J coefficients are scaled with, the citation and the DOI.
# An entry is added only if all these values are confirmed from the source.
HYDROSTATIC_FIGURES = {
    # Table 1 of the paper: second-order hydrostatic J2 and J4, "scaled with GM
    # given in this table and a = 6 378 137 m" (GM without the atmosphere).
    "Chambat2010": {
        "J2": 1.0712e-3,
        "J4": -2.96e-6,
        "GM": 3.986000979e14,
        "r0": 6378137.0,
        "citation": "Chambat, F., Ricard, Y., and Valette, B. (2010). Flattening of the Earth: further "
                    "from hydrostaticity than previously estimated. Geophys. J. Int. 183, 727-732",
        "doi": "10.1111/j.1365-246X.2010.04771.x",
    },
}


def _import_pyshtools():
    """Import pyshtools on first use and return the module."""
    try:
        import pyshtools
    except ImportError as err:
        raise ImportError(
            "Spherical harmonic fields need pyshtools. Install it with: pip install gdrift[sh]"
        ) from err
    return pyshtools


class SphericalHarmonics:
    """One quantity on the sphere as real spherical harmonic coefficients.

    Parameters
    ----------
    coeffs : pyshtools.SHCoeffs or pyshtools.SHGravCoeffs
        The coefficients. A field with a potential reference (GM and r0) is
        an `SHGravCoeffs`.
    units : str
        Units of the sum of the series. For a gravitational potential in the
        usual normalisation (potential = GM / r times the sum), this is "1".
    tide_system : str, optional
        Tide system of the coefficients (for example "tide_free"). pyshtools
        has no tide system, so gdrift keeps it here and does not check it.
    citation : str, optional
        Source of the coefficients.

    Attributes
    ----------
    units, tide_system, citation
        As given.
    """

    def __init__(self, coeffs, units, tide_system=None, citation=None):
        pysh = _import_pyshtools()
        if not isinstance(coeffs, (pysh.SHCoeffs, pysh.SHGravCoeffs)):
            raise TypeError(f"coeffs must be a pyshtools SHCoeffs or SHGravCoeffs, not {type(coeffs).__name__}")
        self._coeffs = coeffs
        if isinstance(coeffs, pysh.SHGravCoeffs):
            # SHGravCoeffs.expand returns the gravity vector, not the sum. The
            # SHCoeffs shares the array (copy=False), so a change of the
            # coefficients in place also changes the series.
            self._series = pysh.SHCoeffs.from_array(
                coeffs.coeffs, normalization=coeffs.normalization, csphase=coeffs.csphase, copy=False)
        else:
            self._series = coeffs
        self.units = units
        self.tide_system = tide_system
        self.citation = citation

    @property
    def coeffs(self):
        """The pyshtools coefficient object (read-only; build a new object for other coefficients)."""
        return self._coeffs

    @classmethod
    def from_file(cls, path):
        """Read and check a "spherical_harmonics" HDF5 file.

        The file holds the arrays "C" and "S" of shape (L+1, L+1), indexed
        [degree, order], and optionally "sigma_C" and "sigma_S" of the same
        shape. The coefficients are kept exactly as stored, C00 included.
        File attributes: "normalisation" (only "4pi"), "csphase" (the
        integer 1 or -1, the pyshtools convention: -1 includes the
        Condon-Shortley phase), "units", optionally "tide_system" and
        "citation", and "GM" (m^3/s^2) and "r0" (m) together for a potential.

        Parameters
        ----------
        path : str or Path
            Local HDF5 file.

        Returns
        -------
        SphericalHarmonics
            With an `SHGravCoeffs` if the file has GM and r0, else an
            `SHCoeffs`.

        Raises
        ------
        ValueError
            If an array or attribute is missing or not valid, or only one of
            GM and r0 is given.
        """
        pysh = _import_pyshtools()
        dataset, attrs, _ = read_dataset_file(path)

        for name in ("C", "S"):
            if name not in dataset:
                raise ValueError(f"{path}: the array '{name}' is missing")
        c, s = dataset["C"], dataset["S"]
        if c.ndim != 2 or c.shape[0] != c.shape[1] or s.shape != c.shape:
            raise ValueError(f"{path}: C and S must both have shape (L+1, L+1), not {c.shape} and {s.shape}")
        coeffs = np.stack([c, s]).astype(float)

        errors = None
        has_sigma = ["sigma_C" in dataset, "sigma_S" in dataset]
        if any(has_sigma):
            if not all(has_sigma):
                raise ValueError(f"{path}: sigma_C and sigma_S must be given together")
            errors = np.stack([dataset["sigma_C"], dataset["sigma_S"]]).astype(float)
            if errors.shape != coeffs.shape:
                raise ValueError(f"{path}: sigma_C and sigma_S must have the shape of C and S")

        for name in ("normalisation", "csphase", "units"):
            if name not in attrs:
                raise ValueError(f"{path}: the attribute '{name}' is missing")
        normalisation = attribute_str(attrs["normalisation"])
        if normalisation != "4pi":
            raise ValueError(f"{path}: normalisation '{normalisation}' is not supported; only '4pi' is")
        csphase = attrs["csphase"]
        if isinstance(csphase, (int, np.integer)) and not isinstance(csphase, bool) and csphase in (1, -1):
            csphase = int(csphase)
        else:
            raise ValueError(f"{path}: csphase must be the integer 1 or -1, not {csphase!r}")

        has_ref = ["GM" in attrs, "r0" in attrs]
        if any(has_ref) and not all(has_ref):
            raise ValueError(f"{path}: GM and r0 must be given together")
        if all(has_ref):
            # set_degree0=False keeps a stored C00 of 0 (pyshtools would set it to 1).
            sh = pysh.SHGravCoeffs.from_array(
                coeffs, gm=float(attrs["GM"]), r0=float(attrs["r0"]), errors=errors,
                normalization="4pi", csphase=csphase, set_degree0=False)
        else:
            sh = pysh.SHCoeffs.from_array(coeffs, errors=errors, normalization="4pi", csphase=csphase)

        tide_system = attribute_str(attrs["tide_system"]) if "tide_system" in attrs else None
        citation = attribute_str(attrs["citation"]) if "citation" in attrs else None
        return cls(sh, units=attribute_str(attrs["units"]), tide_system=tide_system, citation=citation)

    @classmethod
    def from_hydrostatic_figure(cls, name):
        """Build the zonal gravity coefficients of a hydrostatic figure of the Earth.

        The entry `name` of `HYDROSTATIC_FIGURES` gives J2, J4, GM and r0. The
        4pi-normalised coefficients are C20 = -J2 / sqrt(5) and C40 = -J4 / 3.

        To remove the figure from an observed field, bring it to the reference
        of the observed coefficients first, and subtract with pyshtools::

            obs = gdrift.load("2d_gravity_<model>").coeffs.pad(20)
            hyd = gdrift.SphericalHarmonics.from_hydrostatic_figure(name).coeffs
            nonhydrostatic = obs - hyd.change_ref(gm=obs.gm, r0=obs.r0, lmax=20)

        Parameters
        ----------
        name : str
            A key of `HYDROSTATIC_FIGURES`.

        Returns
        -------
        SphericalHarmonics
            A zonal `SHGravCoeffs` of degree 4 (degree 2 if J4 is None), with
            C00 = 1, units "1" and no tide system.

        Raises
        ------
        ValueError
            If `name` is not in `HYDROSTATIC_FIGURES`.
        """
        if name not in HYDROSTATIC_FIGURES:
            available = ", ".join(HYDROSTATIC_FIGURES) or "none"
            raise ValueError(f"Unknown hydrostatic figure '{name}'. Available: {available}")
        pysh = _import_pyshtools()
        entry = HYDROSTATIC_FIGURES[name]
        lmax = 2 if entry.get("J4") is None else 4
        coeffs = np.zeros((2, lmax + 1, lmax + 1))
        coeffs[0, 0, 0] = 1.0
        coeffs[0, 2, 0] = -entry["J2"] / np.sqrt(5.0)
        if lmax == 4:
            coeffs[0, 4, 0] = -entry["J4"] / 3.0
        sh = pysh.SHGravCoeffs.from_array(coeffs, gm=entry["GM"], r0=entry["r0"], normalization="4pi", csphase=1)
        citation = entry.get("citation")
        if entry.get("doi"):
            citation = f"{citation}, doi:{entry['doi']}"
        return cls(sh, units="1", tide_system=None, citation=citation)

    def at(self, xyz):
        """Evaluate the sum of the series at the directions of `xyz`.

        The radius of `xyz` is ignored; the series is evaluated at the
        geocentric latitude and longitude of each point. For a gravitational
        potential the result is the dimensionless sum, not the potential:
        there is no factor GM / r and no upward continuation.

        pyshtools evaluates the series at each point separately, so the cost
        grows with the number of points times the number of coefficients. At
        degree 360, 2,000 points take about 2.4 s (pyshtools 4.14.1). For a
        large number of points at high degree, expand on a grid with
        pyshtools and interpolate.

        Parameters
        ----------
        xyz : array_like, shape (M, 3)
            Cartesian positions.

        Returns
        -------
        ndarray, shape (M,)
            Dimensions of length one are removed.
        """
        xyz = np.atleast_2d(np.asarray(xyz, dtype=float))
        r = np.linalg.norm(xyz, axis=1)
        lat = np.degrees(np.arcsin(xyz[:, 2] / r))
        lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
        return np.squeeze(np.asarray(self._series.expand(lat=lat, lon=lon)))

    def __repr__(self):
        return (f"SphericalHarmonics({type(self.coeffs).__name__}, lmax={self.coeffs.lmax}, "
                f"units={self.units!r}, tide_system={self.tide_system!r})")
