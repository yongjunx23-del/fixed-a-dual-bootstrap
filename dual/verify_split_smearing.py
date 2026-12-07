"""Check both physical measures, exact level inclusions and archived full-angle traces."""

from nested_smearing import (
    ARCHIVE,
    archive_modes,
    cap_geometry,
    columns,
    external_density,
    mass,
    pack,
)
from global_spectrum import R, al, s0, gauss, dec
import json


def verify():
    history = ARCHIVE
    output = {
        "levels": {},
        "embedding": {},
        "mass_error": {},
        "angular_projection_error": {},
        "cap_tail": {},
    }
    for n in range(9):
        keys = columns(n)
        assert (
            len(set(keys)) == len(keys) == 8 * (n + 1) ** 2 + 4 * (n + 1) * (n + 2) // 2
        )
        if n:
            assert keys[: len(columns(n - 1))] == columns(n - 1)
        output["levels"][n] = len(keys)
    pts = gauss(36)
    sb = -3 * al + R(4) / 3
    for fam in ["full_W", "cap_W"]:
        errs = []
        for k in range(4):
            for j in range(4):
                key = (fam, 0, k, j)
                integ = R(0)
                for t, w in pts:
                    if fam == "full_W":
                        s = 4 + (sb - 4) * t * t
                        ds = (sb - 4) * 2 * t
                        c = R(0)
                        width = R(1)
                    else:
                        s = R(4) / 3 - 3 * al / t
                        ds = -3 * al / t**2
                        c, width = cap_geometry(s)
                    integ += (
                        w
                        * ds
                        * sum(
                            wz * width * external_density(key, s, c + width * z)
                            for z, wz in pts
                        )
                    )
                errs.append(abs(integ - int(k == 0 and j == 0)))
        output["mass_error"][fam] = dec(max(errs).upper())
        assert max(errs) < R("1e-60")
    for j in range(5):
        s = R(10)
        err = max(
            abs(
                sum(
                    w * external_density(("full_W", 0, 0, j), s, z) * z.legendre_p(l)
                    for z, w in pts
                )
                - (R(1) / ((sb - 4) * (2 * l + 1)) if l == 2 * j else 0)
            )
            for l in range(0, 24, 2)
        )
        output["angular_projection_error"][j] = dec(err.upper())
        assert err < R("1e-65")
    for s in ["lower", "upper"]:
        arch = json.loads((history / (s + ".json")).read_text())
        cn = archive_modes(arch)
        n = arch["basis"][1]
        coeff = pack(n, cn)
        assert all((a - b).contains(0) for a, b in zip(coeff, pack(n + 1, cn)))
        assert abs(mass(n, coeff) - (-1 if s == "lower" else 1)) < R("1e-55")
        output["embedding"][s] = {
            "level": n,
            "inherited_external": len(arch["external_modes"]),
            "inherited_local": len(arch["locality_modes"]),
            "mass": dec(mass(n, coeff)),
        }
        trace_error = R(0)
        for row in json.loads((history / "physical-endpoints.json").read_text())[s]:
            energy = R(4) / 3 + s0 * R(row["v"])
            for z in (0, 1):
                val = sum(
                    weight * external_density(key, energy, z)
                    for key, weight in cn.items()
                    if key[0] == "panel_W"
                )
                trace_error = max(
                    trace_error, abs(val - R(row["W_at_z" + str(z)])).upper()
                )
        assert trace_error < R("1e-65")
        output["embedding"][s]["max_trace_error"] = dec(trace_error)
    # For f(t)=2t, integrate the projected polynomial independently of the bound.
    # For a finite partial sum the Bernstein estimate with all integers is valid.
    for s in [45, 100, 1000]:
        c, width = cap_geometry(R(s))
        lmax = 128
        tail = R(0)
        for l in range(18, lmax + 1, 2):
            moment = sum(
                w * 2 * t * (c + width * t).legendre_p(l) for t, w in gauss(70)
            )
            tail += (2 * l + 1) * abs(moment)
        upper = (
            width ** (-R(5) / 4)
            * (4 + R(16) / 3)
            * (2 / R.pi()).sqrt()
            * sum(
                (2 * l + 1) / (R(l) * (l + 1) * (R(l) + R(1) / 2).sqrt())
                for l in range(18, lmax + 1, 2)
            )
        )
        assert tail < upper
        output["cap_tail"][s] = {
            "ell_18_to_128": dec(tail),
            "analytic_upper_for_same_spins": dec(upper),
        }
    return output


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
