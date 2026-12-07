"""Checks of normalization, physical contact and T2 at 256 binary bits."""

from global_spectrum import Dr, ne, nm
from global_spectrum import Fields, R, s0, external, local, gauss, geometry, al, au
from threshold_moments import moment_columns
from optimize import cost
import spin_probes


def check():
    f = Fields(max(28, 2 * Dr + 8))
    b = R(1) / 2
    q = (1 - b * b) / (1 + b * b / 2)
    at = f.spectral(b, 1)
    th = f.spectral(R(0), 1, True)
    assert max(abs(at[0][1][i]) for i in range(ne, nm)) == 0
    assert abs(at[0][0][0] - 252 * q**7 * (1 - q) ** 2 / (s0 / q)) < R("1e-60")
    assert all(abs(at[0][0][i]) < R("1e-60") for i, (k, j) in enumerate(external) if j)
    # A sign change inside one cell has zero integrated-vector cost for
    # (A,B)=(0,+1),(0,-1), but the integral of the pointwise cost is positive.
    assert cost(R(0), R(1)) == 0 and cost(R(0), R(-1)) == 2
    assert cost(R(0), R(0)) == 0
    # Compare the monomial and shifted-moment paths at a nontrivial spin.
    spin_probes.model = f
    shifted = spin_probes.spectrum(1 / q, 9, [9])[0]
    direct = f.spectral(b, 9)[9][1]
    for val, coeff in zip(direct, shifted["b"]):
        difference = val - R(shifted["norm"]) * R(coeff)
        scale = max(R(1), abs(val))
        # The shifted path serializes midpoints. At Jacobi degree 20,
        # the direct interval has a wider radius near exact angular zeros.
        assert abs(difference.mid()) < R("1e-55") * scale
        assert difference.abs_upper() < R("1e-49") * scale
    norm = next(moment_columns(1))
    for j, v in enumerate(norm):
        assert abs(v - th[1][1][ne + j] / (R(3) / 2 * 9)) < R("1e-15")
    for q in (R("0.02"), R("0.5")):
        w, a, _ = geometry(q, R("0.37"))
        z = ((w + 3 * a) / (w - a)).sqrt() / (1 - q)
        assert 0 < z < 1
    a0 = ((s0 - al) / (s0 - au)).log() / ((au - al) * R.pi() * s0**4)
    assert abs(th[1][1][ne] * 2 / 3 - a0) < R("1e-15")


if __name__ == "__main__":
    check()
