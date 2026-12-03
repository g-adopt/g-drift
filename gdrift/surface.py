"""Fields on the sphere, stored at Fibonacci points.

A `FibonacciGrid` holds one or more quantities that are defined on the
surface of the sphere (for example seafloor age or the depth of the
lithosphere-asthenosphere boundary). The values are stored at a set of
points that covers the sphere nearly uniformly, and `at` interpolates them
linearly in the triangles of the spherical Delaunay triangulation of the
points. Datasets with the layout "fibonacci_grid" load into this class
through `gdrift.load`.

File layout: an array "coordinates" of shape (N, 3) with the Cartesian
positions of the points (normalised on reading), and one array of shape
(N,) per quantity, each with the attribute "units". The coordinates are
geocentric. The conversion from the source (grid registration, longitude
range, geodetic latitude) is done by the scripts that write the files.
"""

import numpy as np

from .io import read_dataset_file, attribute_str
from .spherical_interpolation import SphericalLinearInterpolator
from .utility import enlist


def lonlat_to_unit(lon, lat):
    """Return unit vectors (M, 3) for geocentric longitude and latitude in degrees.

    `lon` and `lat` are broadcast against each other and flattened.
    """
    lon, lat = np.broadcast_arrays(np.radians(lon), np.radians(lat))
    lon, lat = lon.ravel(), lat.ravel()
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


class FibonacciGrid:
    """Quantities on the sphere at a global set of points, interpolated linearly in triangles.

    The points need not be Fibonacci points, but they must cover the whole
    sphere (see `SphericalLinearInterpolator`).

    Parameters
    ----------
    coordinates : array_like, shape (N, 3)
        Cartesian positions of the points. Only their directions are used.
    fields : dict of str to array_like
        One array of shape (N,) per quantity. NaN marks a point without data.
    units : dict of str to str
        The units of each quantity in `fields`.
    metadata : dict, optional
        Attributes of the file (for example the citation).

    Raises
    ------
    ValueError
        If a shape does not match, a quantity has no units, or the points do
        not cover the whole sphere.
    """

    def __init__(self, coordinates, fields, units, metadata=None):
        coordinates = np.asarray(coordinates, dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[1] != 3:
            raise ValueError(f"coordinates must have shape (N, 3), not {coordinates.shape}")
        n = len(coordinates)
        if not fields:
            raise ValueError("A FibonacciGrid needs at least one quantity")

        self._fields = {}
        self._units = {}
        for label, values in fields.items():
            values = np.asarray(values, dtype=float)
            if values.shape != (n,):
                raise ValueError(f"Quantity '{label}' has shape {values.shape}, expected ({n},)")
            if label not in units:
                raise ValueError(f"Quantity '{label}' has no units")
            self._fields[label] = values
            self._units[label] = str(units[label])

        self._interpolator = SphericalLinearInterpolator(coordinates)
        self.metadata = dict(metadata or {})

    @classmethod
    def from_file(cls, path):
        """Read and check a "fibonacci_grid" HDF5 file.

        Parameters
        ----------
        path : str or Path
            Local HDF5 file with the layout described in the module docstring.

        Returns
        -------
        FibonacciGrid

        Raises
        ------
        ValueError
            If "coordinates" is missing, an array has no "units" attribute,
            or a shape does not match.
        """
        dataset, metadata, attributes = read_dataset_file(path)
        if "coordinates" not in dataset:
            raise ValueError(f"{path}: the array 'coordinates' is missing")
        fields = {k: v for k, v in dataset.items() if k != "coordinates"}
        units = {}
        for label in fields:
            if "units" not in attributes[label]:
                raise ValueError(f"{path}: the array '{label}' has no attribute 'units'")
            units[label] = attribute_str(attributes[label]["units"])
        return cls(dataset["coordinates"], fields, units, metadata=metadata)

    @property
    def coordinates(self):
        """Unit vectors (N, 3) of the points."""
        return self._interpolator.nodes

    @property
    def labels(self):
        """Names of the quantities."""
        return list(self._fields)

    def units(self, label):
        """Return the units of a quantity."""
        self._check_labels([label])
        return self._units[label]

    def values(self, label):
        """Return the values of a quantity at the points."""
        self._check_labels([label])
        return self._fields[label]

    def _check_labels(self, labels):
        missing = [lbl for lbl in labels if lbl not in self._fields]
        if missing:
            raise ValueError(f"Unknown quantities {missing}. Available: {', '.join(self._fields)}")

    def at(self, label, xyz):
        """Interpolate one or more quantities at the directions of `xyz`.

        The radius of `xyz` is ignored: a surface field has the same value
        along each ray from the centre. `label` can be a list, because the
        search for the triangles is the expensive part of a query. For a
        list, the triangles and weights are computed once and used for all
        quantities.

        Parameters
        ----------
        label : str or list of str
            Quantity or quantities.
        xyz : array_like, shape (M, 3)
            Cartesian positions, for example in metres as for
            `EarthModel3D.at`.

        Returns
        -------
        ndarray
            Shape (M,) for one label and (M, n_labels) for a list, with
            dimensions of length one removed (as `EarthModel3D.at`). A value
            is NaN if the value at one of the three vertices of its triangle
            is NaN.
        """
        labels = enlist(label)
        self._check_labels(labels)
        vertices, weights = self._interpolator.locate(np.atleast_2d(xyz))
        values = np.column_stack([self._fields[lbl] for lbl in labels])
        return np.squeeze(self._interpolator.interpolate(values, vertices, weights))

    def at_lonlat(self, label, lon, lat):
        """Interpolate at geocentric longitude and latitude in degrees.

        `lon` and `lat` are broadcast against each other and flattened. See
        `at` for `label` and the shape of the result.
        """
        return self.at(label, lonlat_to_unit(lon, lat))

    def __repr__(self):
        return f"FibonacciGrid({len(self.coordinates)} points, quantities: {', '.join(self.labels)})"

