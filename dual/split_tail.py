"""Absolute real-part spin-tail allowances for the two cap charts (m=1)."""

from math import comb
from flint import arb_poly
from global_spectrum import R, al, s0
from endpoint_costs import polynomial, ball
from nested_smearing import columns, geometry


def sup(p, boxes=128):
    # Bernstein coefficients on each subinterval enclose the range exactly.
    n = p.degree()
    if n < 0:
        return R(0)
    best = R(0)
    for i in range(boxes):
        u = p(arb_poly([R(i) / boxes, R(1) / boxes]))
        for j in range(n + 1):
            z = sum(u[h] * R(comb(j, h)) / comb(n, h) for h in range(j + 1))
            best = max(best, abs(z).upper())
    return best


def allowances(N, L):
    # Includes ds/(2 beta). Compact-panel semicircle U_k has L1 norm <=1.
    # Factors depending on the profile are bounded coefficient by coefficient.
    t = arb_poly([0, 1])
    wb = -3 * al / s0
    kappa = wb / 3
    d0 = (4 * kappa - 2) * (1 - 1 / (2 * wb)) / (2 * (1 + kappa / wb))
    beta0 = ((wb - 1) / (wb + R(1) / 2)).sqrt()
    primary = []
    for j in range(N + 1):
        f = 2 * t * polynomial(j, 0, 1, t)
        f1, f2 = f.derivative(), f.derivative().derivative()
        variation = 2 * abs(f1(0)) + R(8) / 3 * sup(f1) + R(8) / 7 * sup(f2)
        # (2l+1)/(l(l+1)sqrt(l+1/2)) <= 2/l^(3/2); sum over all l>L.
        primary.append(
            (2 / R.pi()).sqrt()
            * 4
            / R(L).sqrt()
            * variation
            * (wb / d0) ** (R(5) / 4)
            * (R(7) / (7 - R(5) / 2)).sqrt()
            / (2 * beta0)
        )
    intervals, meta = geometry()
    compact = {}
    for j in range(N + 1):
        f = 30 * t**2 * (1 - t) ** 2 * polynomial(j, 2, 2, 1 - t)
        H, H1, H2 = [sup(p) for p in (f, f.derivative(), f.derivative().derivative())]
        for panel in range(3, 6):
            c, h = map(R, intervals[panel])
            low, high = c - h, c + h
            best = R(0)
            for ix in range(24):
                w = ball(
                    low + (high - low) * ix / 24, low + (high - low) * (ix + 1) / 24
                )
                g = (1 - 1 / w) ** 2
                af = w * (2 * w - 1) / (4 * w * w - 2 * w + 1)
                width = R(meta["cap_fraction"]) * (R(meta["cap_alpha_limit"]) - af)
                edge = af + width
                inner = ((w - 3 * edge) / ((w + edge) * g)).sqrt().lower()
                # Separate dependency in the range of the angular Jacobian.
                iz = ball(inner, R(1))
                den = 3 + g * iz**2
                b = 8 * w * g * iz / (width * den**2)
                b1 = 8 * w * g * (3 - 3 * g * iz**2) / (width * den**3)
                b2 = -96 * w * g * g * iz * (3 - g * iz**2) / (width * den**4)
                first = abs(b1) * H + b * b * H1
                second = abs(b2) * H + 3 * abs(b * b1) * H1 + b**3 * H2
                best = max(
                    best,
                    (
                        (1 - inner).sqrt() * (2 * first + (1 - inner**2) * second)
                    ).upper(),
                )
            compact[panel, j] = best / (
                2 * (L + 1) * ((low - 1) / (low + R(1) / 2)).sqrt()
            )
    return [
        (
            primary[j] * (R(7) / (2 * k + 7)).sqrt()
            if family == "cap_W"
            else compact[patch, j] if family == "panel_W" and patch >= 3 else R(0)
        )
        for family, patch, k, j in columns(N)
    ]


def contact(v, ns, charts):
    """Physical A columns at omitted spins, used in total B >= ratio*|A| guards."""
    from global_spectrum import waves

    if v == 1:
        return {}
    out = {}
    for ch, ids in charts:
        if ch.full or v <= ch.ab[0] or (ch.ab[1] is not None and v >= ch.ab[1]):
            continue
        e = ch.energy_contact(v)[1]
        delta = (1 - 1 / v) ** 2
        from flint import arb_mat

        # Gauss-exact on the main polynomial cap. The compact cap is smooth
        # in affine a and is independently replayed at a higher angular order.
        from global_spectrum import gauss

        grid = gauss(
            max(
                ch.order if hasattr(ch, "order") else len(ch.grid),
                max(ns) + ch.level + 3,
            )
        )
        if ch.compact:
            fw = v * (2 * v - 1) / (4 * v * v - 2 * v + 1)
            alpha = [fw + ch.frac * (ch.limit - fw) * x for x, w in grid]
            zz = [(v - 3 * a) / ((v + a) * delta) for a in alpha]
        else:
            from nested_smearing import cap_geometry

            c, d = cap_geometry(R(4) / 3 + s0 * v)
            zz = [(c + d * x) ** 2 for x, w in grid]
        from split_spectrum import waves

        ang = arb_mat([[w * z for z in ch.angles(x)] for x, w in grid])
        vals = [waves(z, R(1), max(ns)) for z in zz]
        proj = arb_mat([[f[n] for f in vals] for n in ns]) * ang
        for j, i in enumerate(ids):
            k, l = ch.kj[j]
            out[i] = [proj[h, l] * e[k] / s0 for h in range(len(ns))]
    return out
