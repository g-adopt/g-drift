"""Load a dataset of the registry by its file layout.

Datasets of fields on the sphere and of point observations have a `layout`
in the manifest. `LAYOUT_CLASSES` maps each layout to the class that reads
it, and `load` looks up a dataset, downloads it if needed, and returns an
object of that class. Profiles, thermodynamic tables and 3D models have no
layout and keep their own loaders.

>>> import gdrift
>>> grid = gdrift.load("<dataset name>")
"""

from .datasetnames import DATASET_REGISTRY, LAYOUTS
from .harmonics import SphericalHarmonics
from .io import fetch_dataset
from .observations import PointObservations
from .surface import FibonacciGrid

# The class of each layout follows from its utility class in LAYOUTS, whose
# value is the class name. The registry checks layout and utility when it is
# built, so a manifest entry with a layout always loads with the right class.
_CLASSES = {cls.__name__: cls for cls in (FibonacciGrid, SphericalHarmonics, PointObservations)}
LAYOUT_CLASSES = {layout: _CLASSES[utility.value] for layout, utility in LAYOUTS.items()}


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
