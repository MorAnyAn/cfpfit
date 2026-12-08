from pathlib import Path

import numpy as np
import pytest

from cfpfit import Symmetry, parse_singleaniso_cfp, read_dataset
from cfpfit.stevens import KQ

TEXT = (Path(__file__).parent / "data/singleaniso_excerpt.out").read_text()


def test_parse_j_and_l_tables():
    j = parse_singleaniso_cfp(TEXT, "J")
    l = parse_singleaniso_cfp(TEXT, "L")
    assert j.shape == (27,)
    assert j[KQ.index((2, 0))] == pytest.approx(-12.6660743855704)
    assert j[KQ.index((4, 3))] == pytest.approx(4.61407218569640)
    assert l[KQ.index((2, 0))] == pytest.approx(-17.4488186207411)
    assert l[KQ.index((4, 3))] == pytest.approx(10.4780655461182)


def test_missing_table_raises():
    with pytest.raises(ValueError):
        parse_singleaniso_cfp("nothing here", "J")


def test_read_dataset_and_symmetrize(tmp_path, toy):
    sym, _, rng = toy
    n_atoms = len(sym.rotation) // 3
    ref = rng.normal(size=(n_atoms, 3))
    centre = sym.symmetrize(ref)
    r, o = sym.rotation, np.tile(ref[0], n_atoms)
    np.testing.assert_allclose(r @ (centre - o), centre - o, atol=1e-12)
    pairs = []
    for k in range(3):
        xyz = tmp_path / f"{k}.xyz"
        coords = ref + 0.01 * rng.normal(size=ref.shape)
        xyz.write_text(f"{n_atoms}\nCartesian coordinates in angstrom\n" +
                       "\n".join(f"X {a:.10f} {b:.10f} {c:.10f}" for a, b, c in coords) + "\n")
        pairs.append((xyz, tmp_path / "s.out"))
    (tmp_path / "s.out").write_text(TEXT)
    data = read_dataset(pairs, centre)
    assert data.displacement.shape == (3, 3 * n_atoms) and data.cfp.shape == (3, 27)
