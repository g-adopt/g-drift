"""Load a dataset of the registry by its file layout.

Datasets of fields on the sphere and of point observations have a `layout`
in the manifest. `LAYOUT_CLASSES` maps each layout to the class that reads
it, and `load` looks up a dataset, downloads it if needed, and returns an
object of that class. Profiles, thermodynamic tables and 3D models have no
layout and keep their own loaders.

>>> import gdrift
>>> grid = gdrift.load("<dataset name>")
"""

from .datasetnames import DATASET_REGISTRY, UtilityClass
from .harmonics import SphericalHarmonics
from .io import fetch_dataset
from .observations import PointObservations
from .surface import FibonacciGrid

LAYOUT_CLASSES = {
    "fibonacci_grid": FibonacciGrid,
    "spherical_harmonics": SphericalHarmonics,
    "points": PointObservations,
}


def load(name):
    """Load a dataset that has a `layout` in the manifest.

    Parameters
    ----------
    name : str
        Full registry name of the dataset.

    Returns
    -------
    FibonacciGrid, SphericalHarmonics or PointObservations
        The class of the layout, read with its `from_file`.

    Raises
    ------
    ValueError
        If the dataset is not in the registry or has no known layout.
    """
    layouts = ", ".join(LAYOUT_CLASSES)
    dataset = DATASET_REGISTRY.get_dataset(name)
    if dataset is None:
        raise ValueError(f"Unknown dataset '{name}'. gdrift.load reads datasets with the layouts: {layouts}")
    if dataset.layout not in LAYOUT_CLASSES:
        raise ValueError(
            f"Dataset '{name}' has the layout {dataset.layout!r}, which gdrift.load does not read. "
            f"Layouts: {layouts}. Other datasets load through their own classes.")
    return LAYOUT_CLASSES[dataset.layout].from_file(fetch_dataset(name))


def layout_problems(datasets):
    """Return a message for each dataset whose layout and utility class do not agree.

    A dataset with a layout must have a known layout, and its `utility`
    must be the `UtilityClass` member whose value is the name of the class of
    the layout. Datasets without a layout are not checked.

    Parameters
    ----------
    datasets : iterable of Dataset
        For example ``DATASET_REGISTRY.list_datasets()``.

    Returns
    -------
    list of str
        Empty if all datasets agree.
    """
    problems = []
    for ds in datasets:
        if ds.layout is None:
            continue
        if ds.layout not in LAYOUT_CLASSES:
            problems.append(f"{ds.name}: unknown layout {ds.layout!r}")
            continue
        expected = UtilityClass(LAYOUT_CLASSES[ds.layout].__name__)
        if ds.utility != expected:
            problems.append(f"{ds.name}: layout {ds.layout!r} needs utility {expected.name}, not {ds.utility}")
    return problems
