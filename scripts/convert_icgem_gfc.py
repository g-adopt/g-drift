#!/usr/bin/env python3
"""Convert an ICGEM gravity field model (.gfc) to a gdrift "spherical_harmonics" dataset.

The script reads a static gravity field model in the ICGEM format (Foerste,
Barthelmes and Ince, "The ICGEM-format", https://icgem.gfz.de, file
6defd9f8...pdf) and writes the HDF5 layout that
`gdrift.SphericalHarmonics.from_file` reads. Each model that the script can
convert has an entry in MODELS, with the URL and the pinned sha256 of the
source file. The script refuses a file with another sha256.

Models
------
EGM2008 (dataset 2d_gravity_EGM2008). Source: ICGEM, table of the static
models (https://icgem.gfz.de/tom_longtime), file EGM2008.gfc, 252,140,870
bytes, downloaded on 2026-12-03. Citation from the same ICGEM table: Pavlis,
Holmes, Kenyon and Factor (2012), JGR 117, B04406, doi:10.1029/2011JB008916.
The header of the file gives:

- earth_gravity_constant 0.3986004415E+15 (m^3/s^2) and radius
  0.63781363E+07 (m), written as the attributes GM and r0,
- max_degree 2190, norm fully_normalized, tide_system tide_free,
  errors calibrated.

Neither the ICGEM table nor the file header states a licence.

Conversion
----------
- Degrees 0 to `lmax_kept` (360 for EGM2008) are kept. Degree 360 is far
  above the degrees that mantle studies use (2 to about 50).
- The coefficients are dimensionless (units "1") and are stored without a
  change of scale.
- Normalisation: ICGEM "fully_normalized" is the geodesy normalisation of
  the ICGEM formulas (Barthelmes, 2013, ICGEM STR09/02, eq. 108), stored as
  "4pi" with csphase = 1 (no Condon-Shortley phase), as pyshtools reads ICGEM
  files. A missing "norm" keyword means "fully_normalized" (default of the
  ICGEM format). The script refuses "unnormalized".
- Header: the keywords are read only from the lines above "end_of_head"
  and after "begin_of_head" if the file has one (without it, the header
  starts at the top of the file, as the ICGEM format defines), and only from
  lines whose first token is a keyword. EGM2008.gfc has no begin_of_head and
  free text above the header; none of its lines starts with a keyword. A
  keyword that appears twice is refused, so a line of free text that starts
  with a keyword stops the conversion instead of being read.
- sigma_C and sigma_S are the first two error columns of the file (the
  calibrated errors if the file has "calibrated_and_formal"). A file with
  errors "no" has no sigma arrays.
- Degree 1: EGM2008.gfc has no gfc lines of degree 1. Barthelmes (2013,
  STR09/02, p. 17) states that C10, C11 and S11 are zero if the origin of the
  coordinate system is the geocentre. The script stores zeros if degree 1 is
  absent, and records this in the attribute "degree_1". If degree 1 is
  present, it must be zero.
- Lines of time-variable models (gfct, trnd, asin, acos) are refused.
- The arrays are written without compression, so that the sha256 of the
  output does not depend on the zlib version (4 arrays of 361 x 361 float64,
  about 4.2 MB).

Checks
------
Every (l, m) with m <= l <= lmax_kept (except degree 1, see above) is
present exactly once; C00 = 1; S_l0 = 0; C10 = C11 = S11 = 0; C20 is within
`c20_tolerance` of the value of the model in MODELS (EGM2008: -4.84165e-4,
NOTES/GRAVITY-DATASETS.md).

Usage
-----
    python scripts/convert_icgem_gfc.py EGM2008                 # download, convert, check, report
    python scripts/convert_icgem_gfc.py EGM2008 --source F.gfc  # use a local copy of the source
    python scripts/convert_icgem_gfc.py EGM2008 --write         # also write the files and the manifest

With --write, the file is saved as gdrift/data-sia/<dataset name>.h5 and as
gdrift/data/<sha256>.h5, and the manifest gets the entry of the dataset
with `etag: null` until the upload (docs/dataset-releases.md).
"""
import argparse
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
from gdrift.harmonics import SphericalHarmonics  # noqa: E402

MODELS = {
    "EGM2008": {
        "dataset_name": "2d_gravity_EGM2008",
        "source_file": "EGM2008.gfc",
        "source_url": ("https://icgem.gfz.de/getmodel/gfc/"
                       "c50128797a9cb62e936337c890e4425f03f0461d7329b09a8cc8561504465340/EGM2008.gfc"),
        # sha256 of the ICGEM file, downloaded on 2026-12-03
        "source_sha256": "ab5b524da073e63b5bdceb7ca47a0de07a26dd44a1c5798f39fc98dc80af70fd",
        "lmax_kept": 360,
        "c20": -4.84165e-4,
        "c20_tolerance": 1e-9,
        "year": 2012,
        "author": "Pavlis, N. K., Holmes, S. A., Kenyon, S. C., & Factor, J. K.",
        "citation": ("Pavlis, N. K., Holmes, S. A., Kenyon, S. C., and Factor, J. K. (2012). The development and "
                     "evaluation of the Earth Gravitational Model 2008 (EGM2008). Journal of Geophysical Research: "
                     "Solid Earth 117, B04406."),
        "source": ("Pavlis, N. K., et al. 'The development and evaluation of the Earth Gravitational Model 2008 "
                   "(EGM2008).' Journal of Geophysical Research: Solid Earth 117.B4 (2012)."),
        "doi": "10.1029/2011JB008916",
        "licence": "not stated by the source (ICGEM table and file header)",
        "title": "Earth Gravitational Model 2008 (EGM2008)",
    },
}

HEADER_KEYS = ("product_type", "modelname", "earth_gravity_constant", "radius", "max_degree", "errors",
               "norm", "tide_system")
TIME_VARIABLE_KEYS = ("gfct", "trnd", "asin", "acos")


def _number(token):
    """Parse a number of a .gfc file; some files use the Fortran exponent "d" (EGM2008: "1.0d0")."""
    return float(token.replace("d", "e").replace("D", "E"))


def _header(head):
    """Return the header keywords of the token lists `head`, the lines above end_of_head.

    Only lines whose first token is a keyword of HEADER_KEYS count. The
    format makes all other lines comments (for example "url" and "key", and
    the free text above the header of EGM2008.gfc).

    Raises
    ------
    ValueError
        If a keyword appears twice, for example because a line of free text
        above the header starts with a keyword and the file has no
        begin_of_head.
    """
    header = {}
    for tokens in head:
        if tokens[0] in HEADER_KEYS and len(tokens) > 1:
            if tokens[0] in header:
                raise ValueError(f"The header keyword {tokens[0]} appears twice")
            header[tokens[0]] = tokens[1]
    return header


def parse_gfc(lines, lmax):
    """Read the header and the static coefficients up to degree `lmax` of a .gfc file.

    Parameters
    ----------
    lines : iterable of str
        The lines of the file.
    lmax : int
        Highest degree that is kept. Lines of higher degree are skipped.

    Returns
    -------
    header : dict of str to str
        The first parameter of each keyword of HEADER_KEYS in the header.
    coeffs : dict of str to numpy.ndarray, shape (lmax + 1, lmax + 1)
        "C" and "S", and "sigma_C" and "sigma_S" unless the header has
        errors "no", indexed [l, m], zero where no line was read.
    count : numpy.ndarray of int, shape (lmax + 1, lmax + 1)
        Number of gfc lines read for each (l, m).

    Raises
    ------
    ValueError
        If the file has no end_of_head, has lines of a time-variable model,
        or a gfc line with m > l or too few columns.
    """
    lines = iter(lines)
    head = []
    for line in lines:
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] == "begin_of_head":
            # Lines before begin_of_head are comments
            head = []
        elif tokens[0] == "end_of_head":
            break
        else:
            head.append(tokens)
    else:
        raise ValueError("The file has no end_of_head line")
    header = _header(head)

    has_errors = header.get("errors", "no") != "no"
    names = ("C", "S", "sigma_C", "sigma_S") if has_errors else ("C", "S")
    coeffs = {name: np.zeros((lmax + 1, lmax + 1)) for name in names}
    count = np.zeros((lmax + 1, lmax + 1), dtype=int)
    for line in lines:
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] in TIME_VARIABLE_KEYS:
            raise ValueError(f"'{tokens[0]}' lines (time-variable model) are not supported")
        if tokens[0] != "gfc":
            # Lines with keywords that the format does not define are comments
            continue
        if len(tokens) < 3 + len(names):
            raise ValueError(f"Too few columns in the line: {line.strip()}")
        l, m = int(tokens[1]), int(tokens[2])
        if m > l:
            raise ValueError(f"Order {m} > degree {l} in the line: {line.strip()}")
        if l > lmax:
            continue
        count[l, m] += 1
        for name, token in zip(names, tokens[3:3 + len(names)]):
            coeffs[name][l, m] = _number(token)
    return header, coeffs, count


def check_model(header, coeffs, count, lmax, c20, c20_tolerance):
    """Check a parsed model (see "Checks" in the module docstring).

    Returns
    -------
    bool
        True if degree 1 is absent from the file (and so stored as zero).

    Raises
    ------
    ValueError
        If a check fails.
    """
    if header.get("product_type") != "gravity_field":
        raise ValueError(f"product_type must be gravity_field, not {header.get('product_type')!r}")
    norm = header.get("norm", "fully_normalized")
    if norm != "fully_normalized":
        raise ValueError(f"norm must be fully_normalized, not {norm!r}")
    for key in ("earth_gravity_constant", "radius", "max_degree"):
        if key not in header:
            raise ValueError(f"The header has no {key}")
    if int(header["max_degree"]) < lmax:
        raise ValueError(f"The model goes to degree {header['max_degree']}, below the kept degree {lmax}")

    lower = np.tril(np.ones_like(count, dtype=bool))
    degree_1_absent = not count[1, :2].any()
    expected = lower.astype(int)
    if degree_1_absent:
        expected[1, :2] = 0
    wrong = np.argwhere(count != expected)
    if len(wrong):
        l, m = wrong[0]
        raise ValueError(f"{len(wrong)} (l, m) are missing or repeated, the first ({l}, {m}) "
                         f"with {count[l, m]} lines")

    c, s = coeffs["C"], coeffs["S"]
    if c[0, 0] != 1.0:
        raise ValueError(f"C00 must be 1, not {c[0, 0]}")
    if np.any(s[:, 0] != 0.0):
        raise ValueError("S_l0 must be zero")
    if c[1, 0] != 0.0 or c[1, 1] != 0.0 or s[1, 1] != 0.0:
        raise ValueError(f"C10, C11 and S11 must be zero, not {c[1, 0]}, {c[1, 1]}, {s[1, 1]}")
    if abs(c[2, 0] - c20) > c20_tolerance:
        raise ValueError(f"C20 = {c[2, 0]} is not within {c20_tolerance} of {c20}")
    return degree_1_absent


def file_attributes(model, header, degree_1_absent, lmax):
    """Return the attributes of the output file, in the order they are written."""
    errors = header.get("errors", "no")
    return {
        "title": model["title"],
        "modelname": header["modelname"],
        "normalisation": "4pi",
        # pyshtools convention: 1 excludes the Condon-Shortley phase
        "csphase": np.int64(1),
        "units": "1",
        "GM": float(header["earth_gravity_constant"]),
        "r0": float(header["radius"]),
        "tide_system": header.get("tide_system", "unknown"),
        "errors": f"{errors} (sigma_C and sigma_S)" if errors != "no" else "no",
        "max_degree_source": np.int64(int(header["max_degree"])),
        "max_degree_kept": np.int64(lmax),
        "degree_1": ("absent in the source file, stored as zero (geocentric frame)" if degree_1_absent
                     else "as in the source file"),
        "citation": model["citation"],
        "doi": model["doi"],
        "licence": model["licence"],
        "source_url": model["source_url"],
        "source_file": model["source_file"],
        "source_sha256": model["source_sha256"],
        "comment": (f"Converted from {model['source_file']} (ICGEM) with scripts/convert_icgem_gfc.py of gdrift, "
                    f"degrees 0 to {lmax} of {header['max_degree']}. By Sia Ghelichkhan "
                    "(siavash.ghelichkhan@anu.edu.au)"),
    }


def write_file(path, coeffs, attrs):
    """Write the arrays (uncompressed, see "Conversion") and attributes of a "spherical_harmonics" file."""
    with h5py.File(path, "w") as f:
        for name, values in coeffs.items():
            f.create_dataset(name, data=values)
        for key, value in attrs.items():
            f.attrs[key] = value


def description(model, header, degree_1_absent, lmax):
    """Return the description of the manifest entry."""
    gm = float(header["earth_gravity_constant"])
    r0 = float(header["radius"])
    text = (
        f"{model['title']} as fully normalised (4pi, no Condon-Shortley phase) dimensionless Stokes "
        f"coefficients with their {header.get('errors', 'no')} errors, from the ICGEM file "
        f"{model['source_file']}, truncated from degree {header['max_degree']} to degree {lmax}. "
        f"GM = {gm:.10g} m^3/s^2, r0 = {r0:.10g} m, tide system {header.get('tide_system', 'unknown')}. "
    )
    if degree_1_absent:
        text += "The source has no degree-1 coefficients; they are stored as zero (geocentric frame). "
    return text + f"Licence: {model['licence']}."


def manifest_entry(model, header, degree_1_absent, lmax, fields, sha):
    """Return the manifest entry of the output file, with the arrays `fields` and `etag: None` until the upload."""
    return {
        "name": model["dataset_name"],
        "filename": f"{sha}.h5",
        "type": "GRAVITY_MODEL",
        "utility": "SPHERICAL_HARMONICS",
        "layout": "spherical_harmonics",
        "source": model["source"],
        "doi": model["doi"],
        "year": model["year"],
        "description": description(model, header, degree_1_absent, lmax),
        "author": model["author"],
        "fields": list(fields),
        "sha256": sha,
        "metadata_source": "web_search",
        "metadata_complete": True,
        "etag": None,
    }


def convert(model, source, out):
    """Convert the source file of `model` to `out` and return the manifest entry."""
    release.check_source(source, model["source_sha256"])
    lmax = model["lmax_kept"]
    with open(source) as f:
        header, coeffs, count = parse_gfc(f, lmax)
    degree_1_absent = check_model(header, coeffs, count, lmax, model["c20"], model["c20_tolerance"])
    print(f"{header['modelname']}: max_degree {header['max_degree']}, kept {lmax}, norm "
          f"{header.get('norm', 'fully_normalized')}, tide system {header.get('tide_system')}, "
          f"C20 = {coeffs['C'][2, 0]:.12e}, degree 1 absent: {degree_1_absent}")
    write_file(out, coeffs, file_attributes(model, header, degree_1_absent, lmax))
    sha = release.sha256_hex(out)
    print(f"Output: {out.stat().st_size / 1e6:.2f} MB, sha256 {sha}")
    return manifest_entry(model, header, degree_1_absent, lmax, coeffs, sha)


def main():
    """Download or read the source, convert and check it, and write the files with --write."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=sorted(MODELS))
    parser.add_argument("--source", type=Path, help="Local copy of the source file")
    parser.add_argument("--write", action="store_true", help="Write the files and update datasets.json")
    args = parser.parse_args()
    model = MODELS[args.model]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        source = args.source or release.download(model["source_url"], tmp / model["source_file"])
        out = tmp / "out.h5"
        entry = convert(model, source, out)
        # The class of the layout must accept the file as written
        sh = SphericalHarmonics.from_file(out)
        print(f"Loaded: {sh}, GM {sh.coeffs.gm}, r0 {sh.coeffs.r0}")
        if not args.write:
            print("Dry run: nothing written. Use --write to save the files and update the manifest.")
            return
        release.save_dataset(out, entry)


if __name__ == "__main__":
    main()
