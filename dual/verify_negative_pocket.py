"""Signed locality enclosure and a contact-subtracted external bound on a whole energy interval."""

import argparse
import json
from pathlib import Path
from global_spectrum import R, Dc, ne, al, au, s0, dec, external, leg_coefficients
from endpoint_costs import ball, polynomial
from flint import arb_poly as Poly
from corner import corner


def external_bound(v, n, c, panels):
    sig = s0 * v
    q = 1 / v
    delta = (1 - q) ** 2
    M = (sig + 3 * au) / (sig - au)
    pol = leg_coefficients(n)
    co = [abs(z / pol[-1]) * (delta / M) ** (n - i) for i, z in enumerate(pol)]
    var = Poly([0, 1])
    px = [polynomial(k, 2, 6, var) for k in range(Dc + 1)]
    py = [polynomial(k, 2, 2, var) for k in range(Dc + 1)]
    # Contract the polynomial weights with the frozen coefficients before interval bounding.
    result = R(0)
    xcut = s0 / (-3 * (al + R(0, "1e-65")))
    cut = R(4) / 5
    if not cut < q.lower() < q.upper() < 1:
        raise ValueError("requires q above the regularization split")
    for j in range(panels):
        eta = ball(R(j) / panels, R(j + 1) / panels)
        angular = [p(eta) for p in py]
        coef = [R(0)] * (Dc + 1)
        for val, (k, h) in zip(c, external):
            coef[k] += val * angular[h]
        wpoly = (
            252
            * var**6
            * (1 - var) ** 2
            * sum((t * p for t, p in zip(coef, px)), Poly([]))
        )
        wp = wpoly.derivative()
        ha = 30 * eta**2 * (1 - eta) ** 2

        def value(xi, a, left_branch, derivative=False):
            # Absolute coefficients bound both the partial wave and its derivative in r.
            r = (sig + 3 * a) / (sig - a)
            z = abs(r) / M
            f = sum(t * z**h for h, t in enumerate(co))
            if not derivative:
                return abs(wpoly(xi)) * f
            den = 3 + (1 - xi) ** 2
            ahi = s0 * (den + 2 * (xi - 2) * (1 - xi)) / den**2
            alo = R(0) if left_branch else s0 / (3 * xi**2)
            dr = 4 * sig * ((1 - eta) * alo + eta * ahi) / (sig - a) ** 2
            slope = sum(h * co[h] * z ** (h - 1) for h in range(1, n + 1)) / M
            return abs(wp(xi)) * f + abs(wpoly(xi) * dr) * slope

        def axis(xi, first):
            low = al + R(0, "1e-65") if first else -s0 / (3 * xi)
            top = s0 * (xi - 2) / (3 + (1 - xi) ** 2)
            return (1 - eta) * low + eta * top

        contact = value(q, axis(q, False), False)
        total = R(0)
        for first, left, right, near in [
            (True, R(0), xcut, False),
            (False, xcut, cut, False),
            (False, cut, R(1), True),
        ]:
            for i in range(panels):
                l = left + (right - left) * i / panels
                h = left + (right - left) * (i + 1) / panels
                xi = ball(l, h)
                a = axis(xi, first)
                regular = (2 * sig * xi + s0) / (
                    sig**2 * xi + sig * s0 - a * s0 / (1 - a * xi / s0)
                )
                g = value(xi, a, first)
                if near:
                    # The affine-pole remainder is an integral of the xi derivative.
                    whole = ball(min(l, q.lower()), max(h, q.upper()))
                    deriv = value(whole, axis(whole, False), False, True)
                    upper = abs(regular - 2 / sig) * g + abs(q / sig) * deriv
                else:
                    upper = abs(xi / (sig * (xi - q)) + regular - 3 / sig) * g
                total += (h - l) * upper
        total += abs(q / sig * ((1 - q) / (q - cut)).log()) * contact
        result += ha * total / (panels * R.pi())
    return result.upper()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("witness", type=Path)
    p.add_argument("--v", required=True)
    p.add_argument("--ell", type=int, required=True)
    p.add_argument("--width", default="1e-16")
    p.add_argument("--panels", type=int, default=48)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    c = list(map(R, json.loads(a.witness.read_text())["coefficients"]))
    n = a.ell // 2
    v = R(R(a.v), R(a.width))
    sig = s0 * v
    delta = (1 - 1 / v) ** 2
    M = (sig + 3 * au) / (sig - au)
    row = next(corner(v, [n]))
    lo = sum(z * R(m, r) for z, m, r in zip(c[ne:], row["mid"][ne:], row["rad"][ne:]))
    ext = external_bound(v, n, c, a.panels)
    top = (lo + ext).upper()
    force = max(R(0), -top) * (leg_coefficients(n)[-1] * (M / delta) ** n).lower()
    # h >= -B/beta when B<0; ds'=sigma0 dv and beta<1.
    floor = (force * (2 * a.ell + 1) * s0 * 2 * R(a.width)).lower()
    a.output.write_text(
        json.dumps(
            dict(
                witness=str(a.witness),
                v=a.v,
                halfwidth=a.width,
                ell=a.ell,
                normalized_locality_upper=dec(lo.upper()),
                external_absolute_upper=dec(ext),
                total_scaled_B_upper=dec(top),
                total_scaled_B_lower=dec((lo-ext).lower()),
                interval_cost_lower=dec(floor),
                panels=a.panels,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
