"""Steps that the converters of observed datasets share: source hashes and saving the output.

scripts/convert_icgem_gfc.py and scripts/convert_residual_topography.py
import this module. `check_source` refuses a source file whose sha256 is not
the pinned one. `save_dataset` writes the converted file under the two names
of docs/dataset-releases.md and adds its entry to gdrift/datasets.json.
"""
import json
import shutil
import sys
import urllib.request
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(REPO))
from gdrift.io import file_hash  # noqa: E402

DATA_SIA_DIR = REPO / "gdrift" / "data-sia"
DATA_DIR = REPO / "gdrift" / "data"
MANIFEST_PATH = REPO / "gdrift" / "datasets.json"


def sha256_hex(path):
    """Return the sha256 of a file as hex digits, computed as the loader computes it."""
    # file_hash returns "sha256:<hex>", the format of the manifest checks
    return file_hash(path).split(":", 1)[1]


def check_source(path, expected_sha256):
    """Raise RuntimeError if the sha256 of the source file `path` is not `expected_sha256`."""
    sha = sha256_hex(path)
    if sha != expected_sha256:
        raise RuntimeError(f"{path} has sha256 {sha}, expected {expected_sha256}")


def download(url, path, timeout=1800):
    """Download `url` to `path` and return `path`."""
    print(f"Downloading {url}")
    # Mendeley Data answers 403 to the default User-Agent of urllib
    request = urllib.request.Request(url, headers={"User-Agent": "gdrift-converter"})
    with urllib.request.urlopen(request, timeout=timeout) as response, open(path, "wb") as out:
        shutil.copyfileobj(response, out)
    return Path(path)


def update_manifest(entry):
    """Add the entry to datasets.json, or replace the entry with the same name."""
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    names = [d["name"] for d in manifest["datasets"]]
    if entry["name"] in names:
        manifest["datasets"][names.index(entry["name"])] = entry
    else:
        manifest["datasets"].append(entry)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


def save_dataset(path, entry):
    """Save a converted file and its manifest entry.

    The file is copied to gdrift/data-sia/<dataset name>.h5 (the input of
    scripts/upload_to_s3.py) and to gdrift/data/<sha256>.h5 (where the loader
    finds it before the upload).

    Parameters
    ----------
    path : Path
        The converted file.
    entry : dict
        Its manifest entry. "sha256" and "filename" must match the file.
    """
    sha = sha256_hex(path)
    if entry["sha256"] != sha or entry["filename"] != f"{sha}.h5":
        raise ValueError(f"The manifest entry of {entry['name']} does not match the file (sha256 {sha})")
    DATA_SIA_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, DATA_SIA_DIR / f"{entry['name']}.h5")
    shutil.copyfile(path, DATA_DIR / entry["filename"])
    update_manifest(entry)
    print(f"Wrote gdrift/data-sia/{entry['name']}.h5, gdrift/data/{entry['filename']} and the manifest entry")
