import numpy as np
import pytest

from pyttn import (
    sOP,
    system_modes,
    boson_mode,
    fermion_mode,
    spin_mode,
    tls_mode,
    nlevel_mode,
    dvr_mode,
    hermite_dvr,
    site_operator,
)
from pyttn import ttnpp

BOSON = ["cdag", "cd", "adag", "ad", "bdag", "bd", "c", "a", "b", "n", "cdagc", "cdc", "adaga", "ada", "bdagb", "bdb",
         "x", "q", "p", "ke", "adag^2", "a^3", "n^2", "x^2", "q^3", "p^2", "ke^2", "disp(0.3)"]
FERMION = ["cdag", "cd", "adag", "ad", "fdag", "fd", "c", "a", "f", "n", "cdagc", "cdc", "adaga", "ada", "fdagf", "fdf",
           "v", "jw"]
SPIN = ["s+", "sp", "s-", "sm", "sx", "x", "sy", "y", "sz", "z"]
PAULI = ["s+", "sp", "sigma+", "sigmap", "s-", "sm", "sigma-", "sigmam", "sigmax", "x", "sx", "sigmay", "y", "sy",
         "sigmaz", "z", "sz", "|0><1|", "|1><0|", "|0><0|", "|1><1|"]
DVR = ["q", "x", "q^2", "x^3", "d1", "d1T", "d2", "d2T"]


def nlevel(d):
    return ["|%d><%d|" % (i, j) for i in range(d) for j in range(d)]


def cases():
    out = []
    for d in [2, 3, 5]:
        out += [("boson%d" % d, [boson_mode(d)], 0, lab) for lab in BOSON]
        out += [("spin%d" % d, [spin_mode(d)], 0, lab) for lab in SPIN]
    out += [("fermion", [fermion_mode()], 0, lab) for lab in FERMION]
    out += [("tls", [tls_mode()], 0, lab) for lab in PAULI]
    for d in [3, 4]:
        out += [("nlevel%d" % d, [nlevel_mode(d)], 0, lab) for lab in nlevel(d)]
    out += [("dvr", [dvr_mode(hermite_dvr(6))], 0, lab) for lab in DVR]
    # composite modes, acting on each primitive mode in turn
    out += [("boson3+spin2", [boson_mode(3), spin_mode(2)], 0, lab) for lab in BOSON]
    out += [("boson3+spin2", [boson_mode(3), spin_mode(2)], 1, lab) for lab in SPIN]
    out += [("nlevel3+tls", [nlevel_mode(3), tls_mode()], 1, lab) for lab in PAULI]
    out += [("nlevel3+tls", [nlevel_mode(3), tls_mode()], 0, lab) for lab in nlevel(3)]
    out += [("boson2+boson3", [boson_mode(2), boson_mode(3)], 1, lab) for lab in BOSON]
    return out


DTYPES = [np.complex128] + ([np.float64] if hasattr(ttnpp, "ttn_real") else [])


def build(modes, k, label, use_sparse, dtype):
    sysinf = system_modes(1)
    sysinf[0] = modes
    try:
        return np.asarray(site_operator(sOP(label, k), sysinf, use_sparse=use_sparse, dtype=dtype).todense())
    except RuntimeError:
        return None


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name,modes,k,label", cases())
def test_dense_matches_sparse(name, modes, k, label, dtype):
    """The dense matrix of every default dictionary label equals its sparse (CSR or diagonal) matrix densified."""
    S = build(modes, k, label, True, dtype)
    D = build(modes, k, label, False, dtype)
    assert (S is None) == (D is None)
    if S is None:
        assert dtype == np.float64
        return
    assert S.shape == D.shape
    np.testing.assert_allclose(D, S, rtol=0, atol=1e-14)
