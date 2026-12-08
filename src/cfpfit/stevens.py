"""Real Stevens operators O_k^q (ranks 2, 4, 6) and their rotation about z.

The CFP vector has 27 components ordered k = 2, 4, 6 with q ascending, in a
fixed frame. Normalization follows the Ryabov ESO convention used by
EasySpin's ``stev``, with the common odd-|q| phase of the printed Molcas
pseudo-L matrix.
"""
import numpy as np

RANKS = (2, 4, 6)
KQ = [(k, q) for k in RANKS for q in range(-k, k + 1)]
_FACTORS = {2: [4, 2, 1], 4: [48, 24, 8, 4, 1], 6: [2880, 1440, 360, 60, 12, 6, 1]}


def stevens_operators(j, order=3):
    """Return ``(basis, action, weights)`` for angular momentum ``j``.

    ``basis``: (27, 2j+1, 2j+1) operators. ``weights``: Frobenius norms.
    ``action``: D with ``rot(O_c) = sum_a action[a, c] O_a`` for the active
    rotation by 2*pi/order about z, so a CFP vector transforms as B' = D B.
    """
    m = np.arange(-j, j + 1)
    plus = np.diag(np.sqrt(j * (j + 1) - m[:-1] * (m[:-1] + 1)), -1)
    minus = plus.T
    ops = []
    for k, q in KQ:
        tensor = np.linalg.matrix_power(plus, k)
        for _ in range(k - abs(q)):
            tensor = minus @ tensor - tensor @ minus
        c = 1 / _FACTORS[k][abs(q)] / (2 if q % 2 else 1)
        ops.append(c * (tensor + tensor.T) / 2 if q >= 0 else c * (tensor - tensor.T) / 2j)
    basis = np.array(ops)
    flat = basis.reshape(len(KQ), -1)
    gram = (flat.conj() @ flat.T).real
    weights = np.sqrt(gram.diagonal())
    np.testing.assert_allclose(gram / weights[:, None] / weights, np.eye(len(KQ)), atol=1e-12)
    unitary = np.exp(-2j * np.pi * m / order)
    rotated = (unitary[:, None] * basis * unitary.conj()).reshape(len(KQ), -1)
    action = (flat.conj() @ rotated.T) / gram.diagonal()[:, None]
    np.testing.assert_allclose(action.imag, 0, atol=1e-12)
    action = action.real
    weighted = weights[:, None] * action / weights
    np.testing.assert_allclose(weighted.T @ weighted, np.eye(len(KQ)), atol=1e-12)
    np.testing.assert_allclose(np.linalg.matrix_power(weighted, order), np.eye(len(KQ)), atol=1e-12)
    return basis, action, weights
