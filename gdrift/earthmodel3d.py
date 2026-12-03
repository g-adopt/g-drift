"""Three-dimensional Earth models with KD-tree spatial interpolation.

This module provides a flexible framework for working with 3D gridded data
representing spatially varying properties throughout the Earth's mantle.
The primary use case is loading and querying 3D seismic tomography models,
but the infrastructure supports any 3D geophysical dataset.

Key features:
- KD-tree based nearest-neighbor search for fast spatial queries
- Multiple interpolation kernels (IDW, Gaussian, Wendland, linear)
- Data stored as layers of equal radius are interpolated linearly in the
  spherical triangles of a layer and then linearly in radius
- Coordinate system handling (geographic, Cartesian, normalized)
- Support for multiple quantities per model (e.g., dVs, dVp, density)
- Configurable search radii and neighbor counts

Architecture
------------
The module defines an abstract base class (`AbstractEarthModel`) that
specifies the interface for querying 3D models. The concrete implementation
(`EarthModel3D`) uses scipy's cKDTree for efficient spatial indexing and
supports pluggable interpolation kernels through the `interpolate_to_points`
utility function.

Subclasses (e.g., `SeismicModel` in seismic.py) extend `EarthModel3D` to
provide domain-specific loading and validation logic.

Datasets of 3D models that are not seismic tomography (for example mantle
viscosity) are named "3d_earthmodel_<model>" in the dataset registry and load
directly into an `EarthModel3D` with `EarthModel3D.from_dataset("<model>")`.
`AVAILABLE_EARTH_MODELS_3D` lists their names without the prefix.

Class Hierarchy
---------------
AbstractEarthModel (ABC)
  └── EarthModel3D : KD-tree interpolation with configurable kernels

Key Classes
-----------
EarthModel3D : 3D spatial interpolation container with KD-tree
AbstractEarthModel : Abstract interface for 3D Earth models

Key Methods
-----------
EarthModel3D.set_coordinates : Define the 3D grid coordinates
EarthModel3D.add_quantity : Add a named quantity field to the model
EarthModel3D.at : Query quantities at arbitrary spatial locations
EarthModel3D.from_dataset : Load a "3d_earthmodel_" dataset from the registry

Examples
--------
>>> import gdrift
>>> import numpy as np
>>> # Create a simple 3D model
>>> model = gdrift.EarthModel3D(nearest_neighbours=8, default_max_distance=500e3)
>>> # Define coordinates (Cartesian, normalized to Earth radius)
>>> x = np.linspace(-0.5, 0.5, 10)
>>> y = np.linspace(-0.5, 0.5, 10)
>>> z = np.linspace(-0.5, 0.5, 10)
>>> xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
>>> coords = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
>>> model.set_coordinates(coords)
>>> # Add a quantity (e.g., synthetic velocity perturbation)
>>> dv = np.random.randn(len(coords)) * 0.02
>>> model.add_quantity("dvs", dv, "velocity perturbation")
>>> # Query at a specific location
>>> value = model.at(x=0.1, y=0.2, z=-0.3, quantity="dvs", kernel="idw")
>>>
>>> # Load the 3D viscosity model of Lloyd et al. (2024) from the registry
>>> visc = gdrift.EarthModel3D.from_dataset("Lloyd_et_al_2024_GJI")
>>> xyz = gdrift.geodetic_to_cartesian(-75.0, -100.0, 200e3)  # lat, lon (degrees), depth (m)
>>> log10_eta = visc.at("log10_viscosity", xyz)

Notes
-----
Coordinates can be provided in Cartesian (x, y, z) or geographic (lat, lon, depth)
systems. The `at()` method automatically handles coordinate transformations.
All spatial dimensions are normalized to Earth radius for numerical stability.

See Also
--------
gdrift.seismic.SeismicModel : 3D seismic tomography models
gdrift.utility.interpolate_to_points : Kernel-based interpolation
"""

import warnings
from abc import ABC, abstractmethod
from typing import List, Union
import numpy as np
from scipy.spatial import cKDTree
from .utility import enlist, interpolate_to_points, create_labeled_array
from .spherical_interpolation import NotGlobalError, RepeatedDirectionsError, SphericalLinearInterpolator
from .io import load_dataset
from .datasetnames import DATASET_REGISTRY, DatasetType

# Prefix of the registry names of the 3D datasets that load through
# EarthModel3D.from_dataset. Users give the name without it.
EARTH_MODEL_3D_PREFIX = "3d_earthmodel_"

# Names (without the prefix) of all 3D datasets that are not seismic
# tomography, derived from the registry in the same way as
# AVAILABLE_SEISMIC_MODELS in seismic.py.
AVAILABLE_EARTH_MODELS_3D = [
    ds.name.removeprefix(EARTH_MODEL_3D_PREFIX)
    for ds in DATASET_REGISTRY.filter_by_type(DatasetType.EARTH_MODEL_3D)
]


class AbstractEarthModel(ABC):
    """
    Abstract base class for Earth models.

    Attributes:
        coordinates (None): Placeholder for coordinates, to be defined in subclasses.
        available_fields (dict): Dictionary to store available fields with their labels.

    Methods:
        at(label, *args):
            Abstract method to provide the value of a model for a certain label at point(s).

        check_quantity(quantity):
            Abstract method to check if a quantity is available in the model.

        check_extent(x, y, z):
            Abstract method to check if the given coordinates are within the model's extent.
    """
    @abstractmethod
    def at(self, label: str, *args):
        """ abstract functiont hat provides the value of a model for a certain label at point(s).
        """
        pass

    @abstractmethod
    def check_quantity(self, quantity: str):
        """ Placeholder for checking if a quantity is available in the model.

        Args:
            quantity (str): the name of the quantity to check
        """
        pass

    @abstractmethod
    def check_extent(self, *args):
        """ Placeholder for checking if the given coordinates are within the model's extent.


        Args:
            x, y, z (float or np.array): the coordinates to check
        """
        pass


class EarthModel3D(AbstractEarthModel):
    """Three-dimensional Earth model with KD-tree spatial interpolation.

    A container for 3D gridded geophysical data with efficient spatial queries
    using scipy's cKDTree. Supports multiple interpolation kernels (IDW,
    Gaussian, Wendland, linear, cubic, nearest neighbor) and handles both
    Cartesian and geographic coordinate systems.

    Typical workflow:
    1. Create model: `model = EarthModel3D(nearest_neighbours=8)`
    2. Set coordinates: `model.set_coordinates(x, y, z)`
    3. Add quantities: `model.add_quantity("dvs", dvs_array, "label")`
    4. Query: `value = model.at(lat=45, lon=0, depth=500e3, quantity="dvs")`

    Parameters
    ----------
    nearest_neighbours : int, optional
        Number of nearest neighbors to use for interpolation. Higher values
        produce smoother interpolation but increase computational cost.
        Default is 8 (suitable for most 3D tomography models).
    default_max_distance : float, optional
        Maximum search distance in meters for finding neighbors. Points
        farther than this from all data points return NaN. Default is 200e3
        (200 km), suitable for typical mantle convection resolution.

    Attributes
    ----------
    coordinates : ndarray or None
        Nx3 array of (x, y, z) coordinates in normalized units (scaled to
        R_earth). Set via `set_coordinates()`. None until coordinates are set.
    available_fields : dict
        Dictionary mapping quantity names to (data_array, label) tuples.
        Populated via `add_quantity()`.
    tree : scipy.spatial.cKDTree or None
        KD-tree for fast spatial queries. Built automatically when
        coordinates are set. None until `set_coordinates()` is called.
    nearest_neighbours : int
        Number of neighbors for interpolation (from initialization).
    default_max_distance : float
        Maximum search distance in meters (from initialization).

    Examples
    --------
    >>> import gdrift
    >>> import numpy as np
    >>> # Create synthetic 3D model
    >>> model = gdrift.EarthModel3D(nearest_neighbours=8)
    >>> x = np.linspace(-0.5, 0.5, 10)  # normalized coords
    >>> y = np.linspace(-0.5, 0.5, 10)
    >>> z = np.linspace(-0.5, 0.5, 10)
    >>> xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
    >>> coords = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    >>> model.set_coordinates(coords[:, 0], coords[:, 1], coords[:, 2])
    >>> # Add velocity perturbation
    >>> dvs = np.random.randn(len(coords)) * 0.02
    >>> model.add_quantity("dvs", dvs, "dln(Vs)")
    >>> # Query using geographic coordinates
    >>> value = model.at(lat=45.0, lon=10.0, depth=1000e3, quantity="dvs")

    See Also
    --------
    SeismicModel : Subclass for loading seismic tomography models
    interpolate_to_points : Underlying interpolation engine
    """

    def __init__(self, nearest_neighbours=8, default_max_distance=200e3):
        """Initialize a 3D Earth model with interpolation parameters.

        Parameters
        ----------
        nearest_neighbours : int, optional
            Number of nearest neighbors for interpolation. Default is 8.
        default_max_distance : float, optional
            Maximum search distance in meters. Default is 200e3 (200 km).
        """
        self.coordinates = None
        self.available_fields = {}
        self.tree = None
        # Hard coding the number of nearest neighbors to interpolate from
        self.nearest_neighbours = nearest_neighbours
        # Default maximum distance beyond which we conclude that there are no meaningful close points
        self.default_max_distance = default_max_distance
        # Layered interpolation state — populated by _detect_layer_structure()
        self._n_layers = None
        self._n_points_per_layer = None
        self._unit_tree = None
        self._lateral_interpolator = None
        # "kernel", "triangles" or "layer_idw", set by _interpolation_mode()
        self._mode = None
        self._layer_radii_sorted = None
        self._layer_sort_idx = None

    @classmethod
    def from_dataset(cls, model_name, nearest_neighbours=8, default_max_distance=200e3, labels=None):
        """Load a 3D model that is not seismic tomography from the dataset registry.

        The dataset is "3d_earthmodel_<model_name>" in gdrift/datasets.json.
        It is downloaded on first use and checked against its sha256, as all
        other datasets. All arrays in the file other than "coordinates"
        become quantities of the model.

        Parameters
        ----------
        model_name : str
            Name without the "3d_earthmodel_" prefix, one of
            `AVAILABLE_EARTH_MODELS_3D` (e.g. "Lloyd_et_al_2024_GJI").
        nearest_neighbours : int, optional
            Number of neighbours for the interpolation. Default is 8.
        default_max_distance : float, optional
            Distance in metres beyond which a query returns NaN. Default is
            200e3, which is more than twice the lateral spacing of the
            65,341-point layers that the gridded datasets use (about 88 km).
            Within this distance above the top layer or below the bottom
            layer, a query returns the value of that layer (no
            extrapolation). For the viscosity model of Lloyd et al. (2024),
            this means that points up to 200 km above the surface get the
            crust value, and points up to 200 km below 2891 km get the value
            of the deepest layer.
        labels : list of str, optional
            Load only these quantities. Default is all quantities.

        Returns
        -------
        EarthModel3D
            The model with its coordinates and quantities set.

        Raises
        ------
        ValueError
            If `model_name` is not in `AVAILABLE_EARTH_MODELS_3D`, or a label
            is not in the file.

        Notes
        -----
        The fields are interpolated as stored. A field that spans many
        orders of magnitude is therefore stored as its log10 (for example
        "log10_viscosity" in log10(Pa s)), and the caller converts the
        interpolated value back with ``10 ** value`` if needed.

        The lateral resolution is that of the stored layers (65,341 points,
        about 88 km apart), which can be coarser than the original model.
        The description of each dataset in the registry says how it was
        resampled.
        """
        if model_name not in AVAILABLE_EARTH_MODELS_3D:
            raise ValueError(
                f"Model '{model_name}' not found in available 3D Earth models. "
                f"Choose from: {', '.join(AVAILABLE_EARTH_MODELS_3D)}")
        model = cls(nearest_neighbours=nearest_neighbours, default_max_distance=default_max_distance)
        model._load_dataset_fields(f"{EARTH_MODEL_3D_PREFIX}{model_name}", labels=labels)
        return model

    def _load_dataset_fields(self, dataset_name, labels=None):
        """Read a flat dataset file into the coordinates and quantities of this model.

        The file must contain "coordinates", an (N, 3) array of Cartesian
        positions in metres, and one (N,) array per quantity. This is the
        layout of the seismic models and of the "3d_earthmodel_" datasets.

        Parameters
        ----------
        dataset_name : str
            Full registry name of the dataset, prefix included.
        labels : list of str, optional
            Load only these quantities. Default is all quantities. The list
            given by the caller is not changed.

        Raises
        ------
        ValueError
            If a label is not in the file.
        """
        raw_model = load_dataset(dataset_name)

        # Work on a copy so that the caller's list does not grow
        wanted = list(labels) if labels else list(raw_model.keys())
        for label in wanted:
            if label not in raw_model:
                raise ValueError(f"{label} not present in dataset: {dataset_name}")

        # The coordinates are always needed, whatever quantities are asked for
        self.set_coordinates(raw_model["coordinates"])
        for key in wanted:
            if key != "coordinates":
                self.add_quantity(key, raw_model[key])

    def set_coordinates(self, *args, max_distance=200e3):
        """
        Set the coordinates for the model.

        Parameters:
        coordinates (np.array): The coordinates to set.
        max_distance (float): The maximum distance beyond which we will raise a fat ass warning.
        """
        if self.coordinates is not None:
            raise ValueError("Coordinates are already set. To be safe, start from scratch!")

        self.coordinates = np.column_stack(args)

    def add_quantity(self, label, field):
        """
        Add a quantity to the list of available quantities.

        Parameters:
        quantity (str): The name of the quantity to add.
        """
        if label in self.available_fields:
            raise ValueError(f"{label} has already been set. To be safe, start from scratch!")

        self.available_fields[label] = field

    def check_quantity(self, quantity: Union[str, List[str]]):
        """
        Check if a quantity or quantities are available in the model.

        Parameters:
        quantity (Union[str, List[str]]): The name of the quantity or list of quantities to check.

        Returns:
        bool: True if all quantities are available, False otherwise.
        """

        if isinstance(quantity, str):
            return quantity in self.available_fields.keys()
        elif isinstance(quantity, list):
            return all(q in self.available_fields.keys() for q in quantity)
        else:
            raise TypeError("Quantity must be a string or a list of strings")

    def print_available_fields(self):
        """Print the available fields in the model.
        """
        if not self.available_fields:
            print("No fields available.")
        else:
            print("Available fields:")
            for field in self.available_fields:
                print(f"- {field}")

    def check_extent(self, coordinates):
        """
        Check if the given coordinates are within the model's extent.

        Parameters:
        x, y, z (float): The coordinates to check.

        Returns:
        bool: True if the coordinates are within the extent, False otherwise.
        """
        # Testing the closest point
        distances, _ = self.tree.query(coordinates, k=1)

        if any(distances > self.default_max_distance):
            raise ValueError("The closest point seems to be beyond the maximum meaningful distance for the Earth model")

    def _detect_layer_structure(self):
        """Detect whether coordinates are organized as uniform depth layers.

        Examines the radii of consecutive points: within a layer all points
        share the same radius, so |dr| between consecutive points is ~0.
        At layer boundaries, |dr| jumps.  If every detected block has the
        same size, we have a uniform layered structure and can use the faster
        layered interpolation path.

        Called automatically the first time ``at()`` is invoked.
        """
        if self.coordinates is None or self._n_layers is not None:
            return

        r = np.linalg.norm(self.coordinates, axis=1)
        n_total = len(r)
        if n_total < 2:
            return

        dr = np.abs(np.diff(r))
        median_dr = np.median(dr)
        threshold = max(median_dr * 100, 1.0)
        boundaries = np.where(dr > threshold)[0] + 1
        boundaries = np.concatenate([[0], boundaries, [n_total]])
        layer_sizes = np.diff(boundaries)

        if len(layer_sizes) >= 2 and np.all(layer_sizes == layer_sizes[0]):
            self._n_layers = int(len(layer_sizes))
            self._n_points_per_layer = int(layer_sizes[0])

    def _interpolation_mode(self):
        """Return how `at` interpolates this model, and build its state on first use.

        Returns
        -------
        str
            "kernel" for data that are not layered, "triangles" for layered
            data whose layer points cover the whole sphere, and "layer_idw"
            for layered data whose layer points the triangulation refuses
            (with a warning that gives the reason).
        """
        if self._mode is not None:
            return self._mode

        self._detect_layer_structure()
        if self._n_layers is None:
            self._mode = "kernel"
            return self._mode

        n = self._n_points_per_layer
        r = np.linalg.norm(self.coordinates, axis=1)
        layer_radii = np.array([
            np.mean(r[i * n:(i + 1) * n])
            for i in range(self._n_layers)
        ])
        self._layer_sort_idx = np.argsort(layer_radii)
        self._layer_radii_sorted = layer_radii[self._layer_sort_idx]

        first_layer = self.coordinates[:n]
        try:
            self._lateral_interpolator = SphericalLinearInterpolator(first_layer)
            self._mode = "triangles"
        except (NotGlobalError, RepeatedDirectionsError) as err:
            warnings.warn(
                "The layers of this model are interpolated laterally with inverse distance "
                f"weights instead of linearly in triangles, because: {err}", stacklevel=3)
            norms = np.linalg.norm(first_layer, axis=1, keepdims=True)
            self._unit_tree = cKDTree(first_layer / norms)
            self._mode = "layer_idw"
        return self._mode

    def _lateral_weights(self, query_unit, query_r, kernel=None, **kernel_params):
        """Return the node indices, the weights and the chord distance to the nearest node.

        The nodes are those of one layer, on the unit sphere. The index and
        weight arrays have shape (M, k), with k = 3 for the triangles and
        k = `nearest_neighbours` for the inverse distance weights. In the
        "layer_idw" mode, `kernel` replaces the default weights 1/d² with the
        weights of that kernel, at lateral distances in metres.
        """
        if self._lateral_interpolator is not None:
            vertices, weights = self._lateral_interpolator.locate(query_unit)
            # The nearest of the three vertices stands in for the nearest node.
            vertex_xyz = self._lateral_interpolator.nodes[vertices]
            nearest = np.linalg.norm(vertex_xyz - query_unit[:, np.newaxis, :], axis=2).min(axis=1)
            return vertices, weights, nearest

        dists_2d, idx_2d = self._unit_tree.query(query_unit, k=self.nearest_neighbours)
        with np.errstate(divide="ignore", invalid="ignore"):
            if kernel is None:
                weights = 1.0 / (dists_2d ** 2)
            else:
                weights = self._calculate_kernel_weights(
                    dists_2d * query_r[:, np.newaxis], kernel, **kernel_params)
            weight_sum = np.sum(weights, axis=1, keepdims=True)
            norm_weights = weights / weight_sum
        close = dists_2d[:, 0] < 1e-10
        norm_weights[close] = 0
        norm_weights[close, 0] = 1.0
        return idx_2d, norm_weights, dists_2d[:, 0]

    def _layered_at(self, label, coordinates, extrapolate=False, kernel=None, **kernel_params):
        """Interpolate in two steps: laterally within the layers, then in radius.

        Step 1, lateral: linear interpolation in the spherical triangles of
        the points of a layer. One search serves all layers and all labels.
        In the "layer_idw" mode, inverse distance weighting on a unit-sphere
        KD-tree instead (see `_lateral_weights`).

        Step 2, radial: linear interpolation between the two bracketing
        layers, based on the radius of the query point.
        """
        labels = enlist(label)
        n = self._n_points_per_layer
        layer_radii = self._layer_radii_sorted
        sort_idx = self._layer_sort_idx

        query_r = np.linalg.norm(coordinates, axis=1)
        query_unit = coordinates / query_r[:, np.newaxis]

        idx_2d, norm_weights, nearest_chord = self._lateral_weights(
            query_unit, query_r, kernel=kernel, **kernel_params)

        # Bracketing depth layers (sorted ascending by radius)
        li_above = np.searchsorted(layer_radii, query_r)
        li_above = np.clip(li_above, 1, len(layer_radii) - 1)
        li_below = li_above - 1

        orig_below = sort_idx[li_below]
        orig_above = sort_idx[li_above]

        r_below = layer_radii[li_below]
        r_above = layer_radii[li_above]
        dr = r_above - r_below
        t = np.where(dr > 1.0, (query_r - r_below) / dr, 0.5)
        t = np.clip(t, 0, 1)

        # Field offsets for the two bracketing layers
        offsets_below = orig_below * n
        offsets_above = orig_above * n

        results = []
        for lbl in labels:
            field_data = self.available_fields[lbl]
            interp_below = _weighted_sum(field_data[offsets_below[:, np.newaxis] + idx_2d], norm_weights)
            interp_above = _weighted_sum(field_data[offsets_above[:, np.newaxis] + idx_2d], norm_weights)
            results.append((1 - t) * interp_below + t * interp_above)

        result = np.column_stack(results) if len(results) > 1 else results[0]

        # Out-of-range handling
        if not extrapolate:
            lateral_dist = nearest_chord * query_r
            radial_oor = (
                (query_r < layer_radii[0] - self.default_max_distance)
                | (query_r > layer_radii[-1] + self.default_max_distance)
            )
            out_of_range = (lateral_dist > self.default_max_distance) | radial_oor
            if out_of_range.any():
                if result.ndim > 1:
                    result[out_of_range, :] = np.nan
                else:
                    result[out_of_range] = np.nan

        return np.squeeze(result)

    def at(self, label: Union[str, List[str]], coordinates: np.array, kernel=None, extrapolate=False, **kernel_params):
        """
        Get the value of a quantity at specified coordinates.

        Data stored as layers of equal radius, with the same points in each
        layer, are interpolated linearly in the spherical triangles of the
        points of a layer and then linearly in radius. Other data are
        interpolated with a kernel over the nearest neighbours in 3D. If the
        points of a layer do not cover the whole sphere evenly or have
        repeated directions, a warning gives the reason, and the lateral
        step of layered data is inverse distance weighting (1/d²) over the
        `nearest_neighbours` nodes of a layer, or the weights of `kernel`
        if it is given.

        `label` can be a list, because the neighbour search or the triangle
        weights are the expensive part of a query. For a list, they are
        computed once and used for all quantities.

        Parameters:
        -----------
        label : str or list
            Field label(s) to interpolate
        coordinates : np.ndarray
            Query coordinates (N x 3 array)
        kernel : str, optional
            Interpolation kernel for data that are not layered. If None, uses
            the class attribute ``default_kernel`` (falls back to 'idw').
            Layered data that cover the whole sphere use linear interpolation
            in triangles, and a `kernel` or kernel parameters raise a
            ValueError for them. For other layered data, see above; there
            ``default_kernel`` is not used. Options:
            - 'idw': Inverse distance weighting
            - 'gaussian': Gaussian kernel with adaptive or fixed bandwidth
            - 'idw_power': IDW with adjustable power parameter
            - 'exponential': Exponential decay kernel
            - 'wendland': Wendland compactly supported kernel
        extrapolate : bool, optional
            If False (default), query points whose nearest data point is
            farther than ``default_max_distance`` return NaN.  If True,
            the nearest neighbors are used regardless of distance. For
            layered data, the lateral distance is that to the nearest of the
            three vertices of the triangle (or to the nearest node, for a
            regional model), and a radius more than ``default_max_distance``
            outside the range of the layers also gives NaN.
        **kernel_params : dict
            Kernel-specific parameters:
            - For 'gaussian': sigma (bandwidth, auto-computed if not provided)
            - For 'idw_power': power (default 2.0)
            - For 'exponential': decay_length (default 50000m)
            - For 'wendland': support_radius (default 100000m)

        Returns:
        --------
        np.ndarray
            Interpolated values at query coordinates

        Raises:
        -------
        ValueError
            If `kernel` or kernel parameters are given for layered data that
            cover the whole sphere, or `kernel` is unknown.
        """
        # checking if the quantity is available
        self.check_quantity(label)

        if self.coordinates is None:
            raise ValueError("Coordinates not set for the model")

        mode = self._interpolation_mode()
        if mode == "triangles":
            if kernel is not None or kernel_params:
                raise ValueError(
                    "This model is stored in layers, which are interpolated linearly in spherical "
                    "triangles and then in radius. The kernel arguments do not apply to it; "
                    "call at() without kernel and kernel parameters.")
            return self._layered_at(label, coordinates, extrapolate=extrapolate)
        if mode == "layer_idw":
            return self._layered_at(label, coordinates, extrapolate=extrapolate, kernel=kernel, **kernel_params)

        # Resolve kernel: explicit argument > class default > 'idw'
        if kernel is None:
            kernel = getattr(self, 'default_kernel', 'idw')

        # If the KDtree is not created, create it
        if self.tree is None:
            self.tree = cKDTree(self.coordinates)

        # Finding the nearest points and the indices
        query_kwargs = dict(k=self.nearest_neighbours)
        if not extrapolate:
            query_kwargs['distance_upper_bound'] = self.default_max_distance
        distances, indices = self.tree.query(coordinates, **query_kwargs)

        # When not extrapolating, the KD-tree returns sentinel values
        # (index = n, distance = inf) for neighbors beyond the bound.
        # Replace sentinel indices with 0 to avoid IndexError during lookup;
        # their inf distances produce zero weight in every kernel.
        out_of_range = None
        if not extrapolate:
            n_data = self.tree.n
            sentinel = indices >= n_data
            indices = np.where(sentinel, 0, indices)
            out_of_range = sentinel.all(axis=1)

        # Use kernel-based interpolation
        if kernel == 'idw' and len(kernel_params) == 0:
            # Backward compatibility: use original method for default IDW
            res_dictionary = interpolate_to_points(
                create_labeled_array(self.available_fields, enlist(label)),
                distances,
                indices)
        else:
            # Use new kernel-based interpolation
            res_dictionary = self._interpolate_with_kernels(
                label, coordinates, distances, indices, kernel, **kernel_params)

        # Mark points with no valid neighbors as NaN
        if out_of_range is not None and out_of_range.any():
            if res_dictionary.ndim > 1:
                res_dictionary[out_of_range, :] = np.nan
            else:
                res_dictionary[out_of_range] = np.nan

        return np.squeeze(res_dictionary)

    def _interpolate_with_kernels(self, label, coordinates, distances, indices, kernel='idw', **kernel_params):
        """
        Internal method to handle kernel-based interpolation.
        """
        # Calculate weights using the chosen kernel
        weights = self._calculate_kernel_weights(distances, kernel, **kernel_params)

        # Get the labeled data
        labeled_data = create_labeled_array(self.available_fields, enlist(label))

        # Handle very close points (avoid division by zero)
        min_distance = getattr(self, 'minimum_distance', 1e-3)
        replace_flg = distances[:, 0] < min_distance

        with np.errstate(divide='ignore', invalid='ignore'):
            if len(labeled_data.shape) > 1:
                # Multi-dimensional field
                weighted_sum = np.einsum("ij, ijk -> ik", weights, labeled_data[indices])
                weight_sum = np.sum(weights, axis=1)[:, np.newaxis]
                result = weighted_sum / weight_sum
                result[replace_flg, :] = labeled_data[indices[replace_flg, 0], :]
            else:
                # 1D field
                weighted_sum = np.einsum("ij, ij -> i", weights, labeled_data[indices])
                weight_sum = np.sum(weights, axis=1)
                result = weighted_sum / weight_sum
                result[replace_flg] = labeled_data[indices[replace_flg, 0]]

        return result

    def _calculate_kernel_weights(self, dists, kernel='idw', **kernel_params):
        """
        Calculate interpolation weights using various kernels.

        Parameters:
        -----------
        dists : np.ndarray
            Distances to nearest neighbors
        kernel : str
            Kernel type
        **kernel_params : dict
            Kernel-specific parameters

        Returns:
        --------
        np.ndarray
            Weights for interpolation
        """
        min_distance = getattr(self, 'minimum_distance', 1e-3)

        if kernel == 'idw':
            # Original inverse distance weighting
            safe_dists = np.where(dists < min_distance, min_distance, dists)
            weights = 1 / safe_dists

        elif kernel == 'gaussian':
            # Gaussian kernel: exp(-0.5 * (r/σ)²)
            sigma = kernel_params.get('sigma', None)
            if sigma is None:
                # Adaptive bandwidth: use median distance to k neighbors
                sigma = np.median(dists, axis=1, keepdims=True)
                sigma = np.where(sigma < 1000, 1000, sigma)  # minimum 1km bandwidth
            weights = np.exp(-0.5 * (dists / sigma) ** 2)

        elif kernel == 'idw_power':
            # IDW with adjustable power: 1/r^p
            power = kernel_params.get('power', 2.0)
            safe_dists = np.where(dists < min_distance, min_distance, dists)
            weights = 1 / (safe_dists ** power)

        elif kernel == 'exponential':
            # Exponential decay: exp(-r/λ)
            decay_length = kernel_params.get('decay_length', 50000)  # 50km default
            weights = np.exp(-dists / decay_length)

        elif kernel == 'wendland':
            # Wendland C2 compactly supported kernel
            support_radius = kernel_params.get('support_radius', 100000)  # 100km default
            q = dists / support_radius
            weights = np.zeros_like(q)
            mask = q <= 1.0
            weights[mask] = (1 - q[mask]) ** 4 * (4 * q[mask] + 1)

        else:
            raise ValueError(f"Unknown kernel: {kernel}. Choose from: 'idw', 'gaussian', 'idw_power', 'exponential', 'wendland'")

        return weights


def _weighted_sum(values, weights):
    """Sum values (M, k) with weights (M, k); a node with weight 0 does not contribute.

    A NaN at a node with weight 0 (for example the third vertex of a triangle
    for a query on an edge) does not make the result NaN.
    """
    return np.where(weights > 0, weights * values, 0.0).sum(axis=1)
