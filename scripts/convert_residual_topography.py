#!/usr/bin/env python3
"""Convert published oceanic residual depths to gdrift "points" datasets.

One function per source reads its files and returns the columns and
attributes that `gdrift.PointObservations.from_file` reads. Each source has
an entry in SOURCES with the URL and the pinned sha256 of each file. The
script refuses a file with another sha256.

Both sources give 1-degree bins of water-loaded residual depth in km.
The script stores value, lower and upper in m (multiplied by 1000), and
`lower` and `upper` as absolute values, not errors. What `lower` and
`upper` mean differs between the sources; the file attribute
"bounds_meaning" states it. The kind codes are the same in both datasets:

- 0 "crust_corrected": sediment and crustal corrections applied (circles),
- 1 "upper_limit": the residual depth is an upper limit (downward-pointing
  triangles),
- 2 "lower_limit": the residual depth is a lower limit (upward-pointing
  triangles).

In Holdt et al. (2022) the triangles have the sediment correction only. In
Dunn et al. (2026) some triangles also have a crustal correction (see the
Dunn section).

The longitudes and latitudes are stored as published. Neither source states
whether the latitudes are geodetic or geocentric; the difference is at most
0.19 degree, below the 1-degree bin size.

Holdt et al. (2022), dataset points_residualtopography_Holdt2022_oceanic
-------------------------------------------------------------------------
Files: oceanic_measurements_{circles,up_triangles,down_triangles}_1_deg.xyz of
the Mendeley Data record doi:10.17632/f79bw527cg.1 (licence CC BY 4.0, from
the public API of Mendeley Data; the sha256 in SOURCES are those that the API
lists). 1,312 + 5,098 + 4,464 = 10,874 points. Five columns: longitude,
latitude, residual depth (km), and two error columns (km).

- Bounds of the triangles. Holdt et al. (2022), Fig. 12 (accepted
  manuscript, Cambridge repository, handle 1810/338621): "circles =
  measurements with both sediment and crustal corrections; downward/upward-
  pointing triangles = measurements that are upper/lower limits with only
  sedimentary corrections". The PhD thesis of M. C. Holdt (2022, Cambridge,
  doi:10.17863/CAM.89338), supplementary material, Tables D.1 to D.3, lists
  the same values: D.2 "Maximum residual depth measurements (downwards
  pointing triangles) ... crust is deemed to be thicker than average", D.3
  "Minimum residual depth measurements (upwards pointing triangles) ... crust
  is deemed to be thinner than average". So down_triangles is kind 1
  (upper_limit) and up_triangles is kind 2 (lower_limit).
- Outliers. Two down triangles are far below the rest and are kept as
  published: -7.576 km at 28.103E 33.138N (eastern Mediterranean) and
  -5.856 km at 161.683W 53.367N (Aleutian trench).
- Error columns. The thesis tables give one column "Error, km" per point.
  The Mendeley files give it as two columns, minus and plus the error
  (column 4 <= 0 <= column 5, |column 4 + column 5| <= 0.002 km, rounding).
  The paper shows the measurements "with 1 sigma uncertainties" (Figs. 14
  and 15). lower = value + column 4 and upper = value + column 5.
- Datum. Residual depth zr = zw - zo + Cg (Eq. 1): zw is the depth of the
  water-loaded basement of the optimal plate model of the paper (Section
  3.3), zo the observed water-loaded depth to basement, Cg the geoid
  correction with the geoid of Chambat et al. (2010) (Section 3.4). A
  positive value is shallower than the plate model.

Dunn et al. (2026), dataset points_residualtopography_Dunn2026_southern_ocean
----------------------------------------------------------------------------
Not in the manifest. At 1,301 bins that Holdt et al. (2022) also have, 893
of 1,220 triangles carry the opposite bound type, while the values agree in
sign. Add the dataset after the authors confirm the meaning of i and t.

File: ResidualDepths_SouthernOcean.csv of the Zenodo record
doi:10.5281/zenodo.17234276 (licence CC BY 4.0, md5
5fd0b0a2e2bd280662abb1ef9826c91f as listed by Zenodo). 2,104 points south of
50S, including the measurements of Holdt et al. (2022) south of 50S,
recomputed. Columns: Longitude, Latitude, Age_(Ma), Residual_Depth_(km),
Maximum_Residual_Depth_(km), Minimum_Residual_Depth_(km), Plotting_Symbol.

- Bounds of the symbols. The Zenodo description: the symbol relates to
  "whether or not the residual depth measurement is both sediment and crust
  corrected (c) or an upper (i) or lower (t) limit on residual depth in
  instances where only a sediment correction has been applied". Dunn et al.
  (2026), Fig. 8: "downward/upward pointing triangles = measurements that are
  upper/lower limits". i (inverted triangle in GMT) is kind 1, t is kind 2,
  c is kind 0. Fig. 8 also states that "Triangles within 500 km of crustal
  constraint have had crustal correction applied (Figure 5) but are still
  represented by triangles due to inherent uncertainty in regional
  correction", so a Dunn triangle is not always sediment-corrected only.
- lower and upper. The source does not state what the Minimum and Maximum
  columns mean (they are not described as a 1-sigma error). In 1,321 rows Maximum_Residual_Depth is smaller than
  Minimum_Residual_Depth (all 142 c rows). lower and upper are the smaller
  and the larger of the two columns. In 227 rows (i and t) both columns equal
  the value; they are kept. In one row (data row 197 of the file, 104.81W,
  68.85S) the value lies 2.2 m below both columns; lower and upper of this
  row are NaN. One row (179.83E, 70.69S) appears twice in the file; both
  rows are kept.
- Age_(Ma) is kept as the extra column "age" in Ma.
- Datum. Dunn et al. (2026): the residual depth is "measured relative to
  expected water-loaded depth to basement, zw, as determined from plate
  cooling model" (Fig. 4), "This study utilizes the revised plate model of
  Holdt et al. (2025)" (Section 2.3, doi:10.1029/2024JB029890), and zo is
  "measured relative to the geoid" (Eq. 5). "Full methods can be found in
  Holdt et al. (2022)" (Section 2.1).

Usage
-----
    python scripts/convert_residual_topography.py Holdt2022                 # download, convert, check
    python scripts/convert_residual_topography.py Dunn2026 --source-dir DIR # use local copies of the files
    python scripts/convert_residual_topography.py Holdt2022 --write         # also write files and manifest

With --write, the file is saved as gdrift/data-sia/<dataset name>.h5 and as
gdrift/data/<sha256>.h5, and the manifest gets the entry of the dataset
with `etag: null` until the upload (docs/dataset-releases.md).
"""
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

# Put scripts/ on sys.path, so that the shared module also imports when a
# test loads this script from its path
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import dataset_release as release  # noqa: E402
from gdrift.observations import PointObservations  # noqa: E402

KIND_NAMES = {0: "crust_corrected", 1: "upper_limit", 2: "lower_limit"}
KM_TO_M = 1000.0

_MENDELEY = "https://data.mendeley.com/public-files/datasets/f79bw527cg/files"
_ZENODO = "https://zenodo.org/api/records/17234276/files"

SOURCES = {
    "Holdt2022": {
        "dataset_name": "points_residualtopography_Holdt2022_oceanic",
        "files": {
            "oceanic_measurements_circles_1_deg.xyz": {
                "url": f"{_MENDELEY}/9dcd9b6e-01af-4f7a-9f1e-07e78c3f6bd8/file_downloaded",
                "sha256": "fc5264aa92f127b010a2efc07c2af5d7e69ebb2e40f155f4d8ad2e639b9027ba",
                "kind": 0, "count": 1312},
            "oceanic_measurements_down_triangles_1_deg.xyz": {
                "url": f"{_MENDELEY}/3050eaea-02f1-4066-ad54-86a6d95016e3/file_downloaded",
                "sha256": "388d64533ccb4cb9415666ecae50e81d6bb78016eb5c04fcf7ba4e911c49e010",
                "kind": 1, "count": 4464},
            "oceanic_measurements_up_triangles_1_deg.xyz": {
                "url": f"{_MENDELEY}/1ae298c2-c0f5-4486-a094-74b5d9935ece/file_downloaded",
                "sha256": "75eb7f751cc37af6fc3327c8c64d3ff5262472a8563493e5cf961c8776f6dd19",
                "kind": 2, "count": 5098},
        },
        "record_url": "https://data.mendeley.com/datasets/f79bw527cg/1",
        "data_doi": "10.17632/f79bw527cg.1",
        "licence": "CC BY 4.0",
        "doi": "10.1029/2022JB024391",
        "year": 2022,
        "author": "Holdt, M. C., White, N. J., Stephenson, S. N., & Conway-Jones, B. W.",
        "citation": ("Holdt, M. C., White, N. J., Stephenson, S. N., and Conway-Jones, B. W. (2022). Densely "
                     "sampled global dynamic topographic observations and their significance. Journal of "
                     "Geophysical Research: Solid Earth 127, e2022JB024391."),
        "source": ("Holdt, M. C., et al. 'Densely sampled global dynamic topographic observations and their "
                   "significance.' Journal of Geophysical Research: Solid Earth 127.7 (2022): e2022JB024391."),
        "bounds_meaning": ("lower and upper are the value minus and plus its published 1-sigma uncertainty "
                           "(Holdt et al. 2022, Figs. 14 and 15; thesis of M. C. Holdt, doi:10.17863/CAM.89338, "
                           "Tables D.1 to D.3, column 'Error')."),
        "datum": ("Residual depth zr = zw - zo + Cg (Holdt et al. 2022, Eq. 1): the water-loaded depth to "
                  "oceanic basement of the optimal plate model of Holdt et al. (2022, Section 3.3) minus the "
                  "observed water-loaded depth to basement, with the geoid correction of the geoid of Chambat "
                  "et al. (2010) (Section 3.4). Positive values are shallower than the plate model."),
    },
    "Dunn2026": {
        "dataset_name": "points_residualtopography_Dunn2026_southern_ocean",
        "files": {
            "ResidualDepths_SouthernOcean.csv": {
                "url": f"{_ZENODO}/ResidualDepths_SouthernOcean.csv/content",
                "sha256": "dd0ec916ba5fbf0d1ea48fe30dd347996e05e2117d5ef703b0e97dee83dde5fc",
                "md5": "5fd0b0a2e2bd280662abb1ef9826c91f",
                "count": 2104},
        },
        "record_url": "https://zenodo.org/records/17234276",
        "data_doi": "10.5281/zenodo.17234276",
        "licence": "CC BY 4.0",
        "doi": "10.1029/2025JB033101",
        "year": 2026,
        "author": "Dunn, A. C. A., White, N. J., Larter, R., Slay, P. L., & Holdt, M. C.",
        "citation": ("Dunn, A. C. A., White, N. J., Larter, R., Slay, P. L., and Holdt, M. C. (2026). Mantle "
                     "dynamic topography of the fringing oceanic basins of Antarctica. Journal of Geophysical "
                     "Research: Solid Earth 131, e2025JB033101."),
        "source": ("Dunn, A. C. A., et al. 'Mantle dynamic topography of the fringing oceanic basins of "
                   "Antarctica.' Journal of Geophysical Research: Solid Earth 131.4 (2026): e2025JB033101."),
        "bounds_meaning": ("lower and upper are the published Minimum_Residual_Depth and Maximum_Residual_Depth "
                           "columns, ordered (the two columns are in either order in the source). The source does "
                           "not state what they mean; they are not stated to be a 1-sigma error. In 227 rows they "
                           "equal the value (zero width). In one row they do not bracket the value and are NaN."),
        "datum": ("Water-loaded depth to oceanic basement relative to the geoid, subtracted from the revised "
                  "plate model of Holdt et al. (2025, doi:10.1029/2024JB029890) (Dunn et al. 2026, Fig. 4, Eq. 5 "
                  "and Section 2.3), with the method of Holdt et al. (2022). The plate model differs from that "
                  "of Holdt et al. (2022)."),
    },
}

# The two deepest Holdt values (lon, lat, value in m), named in the description
HOLDT_OUTLIERS = ((28.103, 33.138, -7576.0), (-161.683, 53.367, -5856.0))

DUNN_SYMBOLS = {"c": 0, "i": 1, "t": 2}
DUNN_COLUMNS = ("Longitude", "Latitude", "Age_(Ma)", "Residual_Depth_(km)", "Maximum_Residual_Depth_(km)",
                "Minimum_Residual_Depth_(km)", "Plotting_Symbol")


def read_holdt2022(source_dir):
    """Read the three oceanic files of Holdt et al. (2022), in the order of SOURCES.

    Returns
    -------
    columns : dict of numpy.ndarray
        lon, lat (degrees), value, lower, upper (m) and kind.
    extra : dict
        Empty; the source has no other columns.
    """
    parts = []
    for name, spec in SOURCES["Holdt2022"]["files"].items():
        path = Path(source_dir) / name
        release.check_source(path, spec["sha256"])
        a = np.loadtxt(path, ndmin=2)
        if a.shape != (spec["count"], 5):
            raise ValueError(f"{name}: shape {a.shape}, expected ({spec['count']}, 5)")
        if not (np.all(a[:, 3] <= 0) and np.all(a[:, 4] >= 0)):
            raise ValueError(f"{name}: column 4 must be <= 0 and column 5 >= 0 (minus and plus the error)")
        parts.append((a, spec["kind"]))
    a = np.concatenate([p[0] for p in parts])
    columns = {
        "lon": a[:, 0], "lat": a[:, 1], "value": a[:, 2] * KM_TO_M,
        "lower": (a[:, 2] + a[:, 3]) * KM_TO_M, "upper": (a[:, 2] + a[:, 4]) * KM_TO_M,
        "kind": np.concatenate([np.full(len(p[0]), p[1], dtype=np.int32) for p in parts]),
    }
    return columns, {}


def dunn_bounds(value, maximum, minimum):
    """Return lower and upper from the Maximum and Minimum columns of Dunn et al. (2026).

    The two columns are in either order in the source. lower and upper are
    the smaller and the larger of them, and NaN where they do not bracket
    `value`.
    """
    lower, upper = np.minimum(maximum, minimum), np.maximum(maximum, minimum)
    outside = ~((lower <= value) & (value <= upper))
    return np.where(outside, np.nan, lower), np.where(outside, np.nan, upper)


def read_dunn2026(source_dir):
    """Read ResidualDepths_SouthernOcean.csv of Dunn et al. (2026).

    Returns
    -------
    columns : dict of numpy.ndarray
        lon, lat (degrees), value, lower, upper (m) and kind.
    extra : dict
        "age" in Ma.
    """
    (name, spec), = SOURCES["Dunn2026"]["files"].items()
    path = Path(source_dir) / name
    release.check_source(path, spec["sha256"])
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames) != DUNN_COLUMNS:
            raise ValueError(f"{name}: columns {reader.fieldnames}, expected {DUNN_COLUMNS}")
        rows = list(reader)
    if len(rows) != spec["count"]:
        raise ValueError(f"{name}: {len(rows)} rows, expected {spec['count']}")
    unknown = {r["Plotting_Symbol"] for r in rows} - set(DUNN_SYMBOLS)
    if unknown:
        raise ValueError(f"{name}: unknown plotting symbols {unknown}")

    def column(key):
        return np.array([float(r[key]) for r in rows])

    value = column("Residual_Depth_(km)") * KM_TO_M
    lower, upper = dunn_bounds(value, column("Maximum_Residual_Depth_(km)") * KM_TO_M,
                               column("Minimum_Residual_Depth_(km)") * KM_TO_M)
    columns = {
        "lon": column("Longitude"), "lat": column("Latitude"), "value": value, "lower": lower, "upper": upper,
        "kind": np.array([DUNN_SYMBOLS[r["Plotting_Symbol"]] for r in rows], dtype=np.int32),
    }
    return columns, {"age": column("Age_(Ma)")}


READERS = {"Holdt2022": read_holdt2022, "Dunn2026": read_dunn2026}
EXTRA_UNITS = {"age": "Ma"}


def file_attributes(key):
    """Return the attributes of the output file of source `key`, in the order they are written."""
    src = SOURCES[key]
    return {
        "kind_names": json.dumps({str(k): v for k, v in KIND_NAMES.items()}),
        "loading": "water",
        "datum": src["datum"],
        "units": "m",
        "bounds_meaning": src["bounds_meaning"],
        "bin_size": "1 degree (values averaged in 1-degree bins by the authors)",
        "citation": src["citation"],
        "doi": src["doi"],
        "data_doi": src["data_doi"],
        "licence": src["licence"],
        "source_url": src["record_url"],
        "source_sha256": json.dumps({name: spec["sha256"] for name, spec in src["files"].items()}),
        "comment": (f"Converted from the {key} files with scripts/convert_residual_topography.py of gdrift: "
                    "km to m, lower and upper as absolute values (see the docstring of the script). "
                    "By Sia Ghelichkhan (siavash.ghelichkhan@anu.edu.au)"),
    }


def write_points(path, columns, extra, attrs):
    """Write a "points" file: the columns, the extra columns with units, and the attributes."""
    with h5py.File(path, "w") as f:
        for name, values in columns.items():
            ds = f.create_dataset(name, data=values)
            if name in ("lon", "lat"):
                ds.attrs["units"] = "degrees"
            elif name != "kind":
                ds.attrs["units"] = "m"
        for name, values in extra.items():
            f.create_dataset(name, data=values).attrs["units"] = EXTRA_UNITS[name]
        for k, v in attrs.items():
            f.attrs[k] = v


def description(key, columns):
    """Return the description of the manifest entry of source `key`."""
    src = SOURCES[key]
    counts = {name: int((columns["kind"] == k).sum()) for k, name in KIND_NAMES.items()}
    if key == "Holdt2022":
        deepest = np.argsort(columns["value"])[:len(HOLDT_OUTLIERS)]
        found = [(columns["lon"][i], columns["lat"][i], columns["value"][i]) for i in deepest]
        if not np.allclose(found, HOLDT_OUTLIERS) or not np.all(columns["kind"][deepest] == 1):
            raise ValueError(f"The deepest values {found} are not HOLDT_OUTLIERS")
        return (
            f"Oceanic residual depths of Holdt et al. (2022): all {len(columns['kind']):,} measurements averaged "
            f"in 1-degree bins, from the three oceanic files of Mendeley Data doi:{src['data_doi']} (licence "
            f"{src['licence']}). Water-loaded, relative to the geoid and to the optimal plate model of the paper; "
            "positive values are shallower than the plate model. kind: crust_corrected (circles, "
            f"{counts['crust_corrected']:,}; sediment and crustal corrections), upper_limit (downward triangles, "
            f"{counts['upper_limit']:,}; sediment correction only, crust deemed thicker than average) and "
            f"lower_limit (upward triangles, {counts['lower_limit']:,}; crust deemed thinner than average), "
            "from Fig. 12 of the paper and Tables D.1 to D.3 of the thesis of M. C. Holdt "
            "(doi:10.17863/CAM.89338). lower and upper are the value minus and plus its 1-sigma error. "
            "Two down triangles far below the rest are kept as published: -7,576 m at 28.1E 33.1N (eastern "
            "Mediterranean) and -5,856 m at 161.7W 53.4N (Aleutian trench). "
            "Converted from km to m; coordinates as published."
        )
    return (
        f"Southern Ocean residual depths of Dunn et al. (2026): {len(columns['kind']):,} measurements south of "
        "50S averaged in 1-degree bins, with the measurements of Holdt et al. (2022) south of 50S recomputed, "
        f"from ResidualDepths_SouthernOcean.csv of Zenodo doi:{src['data_doi']} (licence {src['licence']}). "
        "Water-loaded, relative to the geoid and to the plate model of Holdt et al. (2025), so the datum differs "
        f"from Holdt et al. (2022). kind from Plotting_Symbol: crust_corrected (c, {counts['crust_corrected']:,}), "
        f"upper_limit (i, {counts['upper_limit']:,}) and lower_limit (t, {counts['lower_limit']:,}), from the "
        "Zenodo description and Fig. 8 of the paper. Triangles have the sediment correction, and those within "
        "500 km of a crustal constraint also an interpolated crustal correction (Fig. 8). lower and upper are "
        "the smaller and the larger of the Minimum and Maximum columns, which are in either order in the source "
        "and whose meaning the source does not state (not a 1-sigma error); they equal the value in "
        f"{int((columns['lower'] == columns['upper']).sum())} rows and are NaN in "
        f"{int(np.isnan(columns['lower']).sum())} row where they do not bracket the value. Extra column age "
        "(Ma). Converted from km to m; coordinates as published."
    )


def manifest_entry(key, columns, extra, sha):
    """Return the manifest entry of the output file of source `key`, with `etag: None` until the upload."""
    src = SOURCES[key]
    return {
        "name": src["dataset_name"],
        "filename": f"{sha}.h5",
        "type": "RESIDUAL_TOPOGRAPHY",
        "utility": "POINT_OBSERVATIONS",
        "layout": "points",
        "source": src["source"],
        "doi": src["doi"],
        "year": src["year"],
        "description": description(key, columns),
        "author": src["author"],
        "fields": list(columns) + list(extra),
        "sha256": sha,
        "metadata_source": "web_search",
        "metadata_complete": True,
        "etag": None,
    }


def convert(key, source_dir, out):
    """Convert the files of source `key` in `source_dir` to `out` and return the manifest entry."""
    columns, extra = READERS[key](source_dir)
    counts = {name: int((columns["kind"] == k).sum()) for k, name in KIND_NAMES.items()}
    print(f"{key}: {len(columns['kind'])} points, {counts}, value {columns['value'].min():.0f} to "
          f"{columns['value'].max():.0f} m")
    write_points(out, columns, extra, file_attributes(key))
    sha = release.sha256_hex(out)
    print(f"Output: {out.stat().st_size / 1e3:.0f} kB, sha256 {sha}")
    return manifest_entry(key, columns, extra, sha)


def main():
    """Download or read the source files, convert and check them, and write the files with --write."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=sorted(SOURCES))
    parser.add_argument("--source-dir", type=Path, help="Directory with local copies of the source files")
    parser.add_argument("--write", action="store_true", help="Write the files and update datasets.json")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        source_dir = args.source_dir
        if source_dir is None:
            source_dir = tmp
            for name, spec in SOURCES[args.source]["files"].items():
                release.download(spec["url"], tmp / name)
        out = tmp / "out.h5"
        entry = convert(args.source, source_dir, out)
        # The class of the layout must accept the file as written
        PointObservations.from_file(out)
        if not args.write:
            print("Dry run: nothing written. Use --write to save the files and update the manifest.")
            return
        release.save_dataset(out, entry)


if __name__ == "__main__":
    main()
