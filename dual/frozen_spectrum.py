"""Angular projections contracted with frozen weights before the spin transform."""

from flint import arb_mat
from global_spectrum import (
    R,
    s0,
    al,
    au,
    yl,
    yu,
    gauss,
    geometry,
    jacobi,
    waves,
)


def powers(x, n):
    vals = [R(1)]
    for _ in range(n):
        vals.append(vals[-1] * x)
    return vals


class FrozenSpectrum:
    def __init__(self, model, coefficients, count):
        self.model = model
        self.count = count
        Dr = model.locality_degree
        ne = len(model.external_modes)
        if coefficients.nrows() != ne + len(model.locality_modes):
            raise ValueError("coefficient count does not match the global trial space")
        self.c_ext = arb_mat(
            [
                [coefficients[k, i] for i in range(coefficients.ncols())]
                for k in range(ne)
            ]
        )
        self.weights = model.weights * self.c_ext
        self.local = []
        for j in range(coefficients.ncols()):
            matrix = arb_mat(Dr + 1, Dr + 1)
            for h, (p, k) in enumerate(model.locality_modes):
                matrix[p, k] = coefficients[ne + h, j]
            self.local.append(matrix)
        self.yquad = gauss((count + Dr + 2) // 2)
        self.yweights = arb_mat(
            [[w * t for t in jacobi(x, Dr, 0, 0)] for x, w in self.yquad]
        )
        self.nw = coefficients.ncols()

    def evaluate(self, beta):
        Dc, Dr = self.model.external_degree, self.model.locality_degree
        external = self.model.external_modes
        q = (1 - beta**2) / (1 + beta**2 / 2)
        sig = s0 / q
        delta = (1 - q) ** 2
        n = self.count

        def ra(a):
            return (sig + 3 * a) / (sig - a)

        scale = max(
            abs(z - delta)
            for z in (ra(al), ra(au), 1 + 4 * yl / sig**3, 1 + 4 * yu / sig**3)
        )

        def shifted(a):
            return (ra(a) - delta) / scale

        ext = []
        for w, a, xe in self.model.nodes:
            k = (
                (2 * sig - 3 * a)
                * xe
                / (sig * (sig - w) * (sig**2 + sig * w + w**2 - xe))
            )
            ext.append([k * z for z in powers(shifted(a), n)])
        ext = arb_mat(ext).transpose() * self.weights
        e = [252 * q**6 * (1 - q) ** 2 * t for t in jacobi(q, Dc, 2, 6)]
        angular = (
            arb_mat([[e[p] * row[k] for p, k in external] for row in self.model.ang])
            * self.c_ext
        )
        ap = [geometry(q, t)[1] for t, w in self.model.theta]
        contact = arb_mat([powers(shifted(a), n) for a in ap]).transpose() * angular
        corr = (
            q
            / sig
            * ((1 - q).log() - q.log() - sum(w / (t - q) for t, w in self.model.xis))
        )
        moments = (ext + contact * corr) / R.pi()
        A = (
            arb_mat([waves(ra(a) / delta, R(1), n) for a in ap]).transpose() * angular
        ) * (q / sig)
        aa = arb_mat(
            [powers(shifted(a), n) for a, w in self.model.aa]
        ).transpose() * arb_mat([[t / (sig - a) for t in w] for a, w in self.model.aa])
        yy = (
            arb_mat(
                [
                    powers((1 + 4 * (yl + (yu - yl) * t) / sig**3 - delta) / scale, n)
                    for t, w in self.yquad
                ]
            ).transpose()
            * self.yweights
        )
        for h in range(min(n + 1, Dr)):
            for j in range(h + 1, Dr + 1):
                yy[h, j] = 0
        one = (1 - delta) / scale
        for i, c in enumerate(self.local):
            products = aa * c * yy.transpose()
            cumul = R(0)
            for h in range(1, n + 1):
                first = sum(products[d, h - 1 - d] for d in range(h))
                moments[h, i] += (first / scale - 8 * cumul / scale**2) / (
                    sig**4 * R.pi()
                )
                cumul = first + one * cumul
        mixing = arb_mat(n + 1, n + 1)
        for j in range(n + 1):
            c = R(1)
            mixing[j, 0] = 1
            for k in range(j):
                c *= (j - k) * (j + R(1) / 2 + k) * scale / (delta * (k + 1) ** 2)
                mixing[j, k + 1] = c
        return A, mixing * moments
