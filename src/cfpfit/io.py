"""Readers: OpenMolcas SINGLE_ANISO CFP tables, XYZ files, datasets."""
import re
from pathlib import Path

import numpy as np

from .stevens import KQ
from .surface import Dataset

_HEADERS = {"J": "basis of Pseudospin Eigenfunctions", "L": "basis of Pseudo-L Eigenfunctions"}
_ROW = re.compile(r"^\s*(2|4|6)\s*\|\s*(-?\d+)\s*\|\s*[\d.]+\s*\|\s*([+-]?\d+\.\d+(?:[Ee][+-]?\d+)?)\s*\|", re.M)


def parse_singleaniso_cfp(text, space="J"):
    """Return the 27 ESO CFPs (cm^-1; k = 2, 4, 6, q ascending) from SINGLE_ANISO output text.

    ``space='J'`` reads the table that follows the splitting matrix in the pseudospin
    (lowest J multiplet) basis; ``'L'`` the pseudo-L table. The first complete ESO
    table after that header is used. Raises ValueError if it is missing or incomplete.
    """
    if space not in _HEADERS:
        raise ValueError("space must be 'J' or 'L'")
    start = text.find(_HEADERS[space])
    if start < 0:
        raise ValueError(f"no {space} splitting-matrix header found")
    tail = text[start:]
    marker = tail.find("Extended Stevens Operators (ESO)")
    if marker < 0:
        raise ValueError(f"no ESO table found after the {space} header")
    tail = tail[marker:]
    stop = tail.find("Irreducible Tensor Operators")
    if stop > 0:       # keep only the ESO table, not the ITO table that follows
        tail = tail[:stop]
    rows = [(int(k), int(q), float(v)) for k, q, v in _ROW.findall(tail)]
    if [(k, q) for k, q, _ in rows[:27]] != KQ:
        raise ValueError("CFP table is missing or not in k = 2, 4, 6 / q ascending order")
    return np.array([v for _, _, v in rows[:27]])


def read_xyz(path):
    """Return (symbols, coordinates (N, 3) in angstrom). The comment line is ignored."""
    lines = Path(path).read_text().splitlines()
    n = int(lines[0])
    rows = [line.split() for line in lines[2:2 + n]]
    return [r[0] for r in rows], np.array([r[1:4] for r in rows], float)


def read_dataset(pairs, centre, space="J"):
    """Build a Dataset from ``[(xyz_path, molcas_output_path), ...]``.

    ``centre``: (3N,) symmetrized reference coordinates in angstrom (see
    ``Symmetry.symmetrize``). Atom order must match in every xyz file.
    """
    u, y = [], []
    for xyz, out in pairs:
        _, coords = read_xyz(xyz)
        flat = coords.ravel()
        if flat.shape != np.shape(centre):
            raise ValueError(f"{xyz}: coordinate count differs from the reference")
        u.append(flat - centre)
        y.append(parse_singleaniso_cfp(Path(out).read_text(), space))
    return Dataset(np.array(u), np.array(y))


def dataset_from_hdf5(path, centre, displacement_key="X_coords", cfp_key="Y"):
    """Read the ml-cfp HDF5 layout (absolute coordinates and CFPs) into a Dataset."""
    import h5py
    with h5py.File(path, "r") as f:
        x = f[displacement_key][:].astype(float)
        y = f[cfp_key][:].astype(float)
    return Dataset(x - centre, y)


def save_dataset(path, data):
    np.savez_compressed(path, displacement=data.displacement, cfp=data.cfp)


def load_dataset(path):
    with np.load(path) as a:
        return Dataset(a["displacement"], a["cfp"])
