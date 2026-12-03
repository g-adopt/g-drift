"""Point observations on the surface of the Earth, with bounds and kinds.

`PointObservations` holds a table of observations at longitude and latitude
points, for example residual topography. Each observation has a value and a
lower and an upper bound (absolute values, not errors), and an integer kind
with a name (for example the type of the measurement). Other columns of the
same length (for example the age of the seafloor) are kept by name. Datasets
with the layout "points" load into this class through `gdrift.load`.

File layout: arrays "lon", "lat" (geocentric degrees), "value", "lower",
"upper" and "kind" (integer), all of length N, and any number of extra
arrays of length N. File attributes: "kind_names" (JSON text that maps each
kind to its name), "loading" ("water" or "air"), "datum" and "units" ("m").
"""

import json

import numpy as np

from .io import read_dataset_file, attribute_str

LOADINGS = ("water", "air")
REQUIRED_COLUMNS = ("lon", "lat", "value", "lower", "upper", "kind")


class PointObservations:
    """A table of point observations with bounds, kinds and extra columns.

    Parameters
    ----------
    lon, lat : array_like, shape (N,)
        Geocentric longitude and latitude in degrees.
    value, lower, upper : array_like, shape (N,)
        The observation and its bounds, in `units`. A bound can be NaN or
        infinite where the source gives none.
    kind : array_like of int, shape (N,)
        The kind of each observation, a key of `kind_names`.
    kind_names : dict of int to str
        The name of each kind.
    loading : str
        "water" or "air": the load above the surface that the values assume.
    datum : str
        The reference surface of the values.
    units : str, optional
        Units of value, lower and upper. Default "m".
    extra : dict of str to array_like, optional
        Other columns of length N.
    metadata : dict, optional
        Attributes of the file (for example the citation).

    Raises
    ------
    ValueError
        If the lengths differ, a longitude or latitude is not finite, a
        latitude is outside [-90, 90], `loading` is not valid, a kind has no
        name, two kinds have the same name, or ``lower <= value <= upper``
        fails where all three are finite.
    """

    def __init__(self, lon, lat, value, lower, upper, kind, kind_names, loading, datum,
                 units="m", extra=None, metadata=None):
        columns = {
            "lon": np.asarray(lon, dtype=float),
            "lat": np.asarray(lat, dtype=float),
            "value": np.asarray(value, dtype=float),
            "lower": np.asarray(lower, dtype=float),
            "upper": np.asarray(upper, dtype=float),
            "kind": np.asarray(kind),
        }
        for name, col in (extra or {}).items():
            if name in columns:
                raise ValueError(f"The extra column '{name}' has the name of a fixed column")
            columns[name] = np.asarray(col)
        n = len(columns["value"])
        for name, col in columns.items():
            if col.shape != (n,):
                raise ValueError(f"Column '{name}' has shape {col.shape}, expected ({n},)")
        if not np.issubdtype(columns["kind"].dtype, np.integer):
            raise ValueError(f"Column 'kind' must be integer, not {columns['kind'].dtype}")
        if not (np.all(np.isfinite(columns["lon"])) and np.all(np.isfinite(columns["lat"]))):
            raise ValueError("Longitude and latitude must be finite")
        if np.any(np.abs(columns["lat"]) > 90):
            raise ValueError("Latitude must be in [-90, 90] degrees")

        if loading not in LOADINGS:
            raise ValueError(f"loading must be one of {LOADINGS}, not '{loading}'")
        kind_names = {int(k): str(v) for k, v in kind_names.items()}
        if len(set(kind_names.values())) != len(kind_names):
            raise ValueError(f"Two kinds have the same name in kind_names: {kind_names}")
        unnamed = sorted(set(np.unique(columns["kind"]).tolist()) - set(kind_names))
        if unnamed:
            raise ValueError(f"The kinds {unnamed} have no name in kind_names")

        v, lo, up = columns["value"], columns["lower"], columns["upper"]
        finite = np.isfinite(v) & np.isfinite(lo) & np.isfinite(up)
        bad = finite & ~((lo <= v) & (v <= up))
        if bad.any():
            raise ValueError(
                f"{bad.sum()} observations violate lower <= value <= upper, "
                f"the first at index {np.flatnonzero(bad)[0]}")

        self._columns = columns
        self.kind_names = kind_names
        self.loading = loading
        self.datum = datum
        self.units = units
        self.metadata = dict(metadata or {})

    @classmethod
    def from_file(cls, path):
        """Read and check a "points" HDF5 file (layout in the module docstring).

        Raises
        ------
        ValueError
            If a required array or attribute is missing, an array has another
            length, the units are not "m", or a check of the constructor fails.
        """
        dataset, attrs, _ = read_dataset_file(path)
        missing = [c for c in REQUIRED_COLUMNS if c not in dataset]
        if missing:
            raise ValueError(f"{path}: the arrays {missing} are missing")
        for name in ("kind_names", "loading", "datum", "units"):
            if name not in attrs:
                raise ValueError(f"{path}: the attribute '{name}' is missing")
        units = attribute_str(attrs["units"])
        if units != "m":
            raise ValueError(f"{path}: units must be 'm', not '{units}'")
        kind_names = json.loads(attribute_str(attrs["kind_names"]))
        extra = {k: v for k, v in dataset.items() if k not in REQUIRED_COLUMNS}
        metadata = {k: v for k, v in attrs.items() if k not in ("kind_names", "loading", "datum", "units")}
        return cls(**{c: dataset[c] for c in REQUIRED_COLUMNS}, kind_names=kind_names,
                   loading=attribute_str(attrs["loading"]), datum=attribute_str(attrs["datum"]),
                   units=units, extra=extra, metadata=metadata)

    @property
    def lon(self):
        """Geocentric longitude in degrees."""
        return self._columns["lon"]

    @property
    def lat(self):
        """Geocentric latitude in degrees."""
        return self._columns["lat"]

    @property
    def value(self):
        """The observed values."""
        return self._columns["value"]

    @property
    def lower(self):
        """Lower bounds of the values."""
        return self._columns["lower"]

    @property
    def upper(self):
        """Upper bounds of the values."""
        return self._columns["upper"]

    @property
    def kind(self):
        """Integer kind of each observation."""
        return self._columns["kind"]

    @property
    def columns(self):
        """Names of all columns, the fixed columns first."""
        return list(self._columns)

    def __getitem__(self, name):
        if name not in self._columns:
            raise KeyError(f"No column '{name}'. Columns: {', '.join(self._columns)}")
        return self._columns[name]

    def __len__(self):
        return len(self._columns["value"])

    def select(self, kind):
        """Return the observations of one or more kinds as a new `PointObservations`.

        Parameters
        ----------
        kind : str, int, or a list, tuple or array of them
            Names or integer codes of the kinds.

        Raises
        ------
        ValueError
            If a name or code is not in `kind_names`, or a code is not an
            integer.
        """
        codes_by_name = {v: k for k, v in self.kind_names.items()}
        if isinstance(kind, (list, tuple, np.ndarray)):
            requested = list(np.asarray(kind, dtype=object).ravel())
        else:
            requested = [kind]
        codes = []
        for k in requested:
            if isinstance(k, str):
                if k not in codes_by_name:
                    raise ValueError(f"Unknown kind '{k}'. Kinds: {', '.join(codes_by_name)}")
                codes.append(codes_by_name[k])
            elif isinstance(k, (int, np.integer)) and not isinstance(k, (bool, np.bool_)):
                if int(k) not in self.kind_names:
                    raise ValueError(f"Unknown kind {k}. Kinds: {sorted(self.kind_names)}")
                codes.append(int(k))
            else:
                raise ValueError(f"A kind is a name or an integer code, not {k!r}")
        mask = np.isin(self.kind, codes)
        selected = {name: col[mask] for name, col in self._columns.items()}
        fixed = {c: selected.pop(c) for c in REQUIRED_COLUMNS}
        return PointObservations(**fixed, kind_names=self.kind_names, loading=self.loading, datum=self.datum,
                                 units=self.units, extra=selected, metadata=self.metadata)

    def __repr__(self):
        return (f"PointObservations({len(self)} observations, kinds: {', '.join(self.kind_names.values())}, "
                f"loading={self.loading!r})")
