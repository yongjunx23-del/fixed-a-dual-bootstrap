"""Interval inputs shared by all degree and spectral truncations."""

import json
from pathlib import Path
from global_spectrum import R, dec, external
from threshold_quadrature import external_strip, locality_strip
from endpoint_costs import endpoint_data, max_jacobi
from optimize import threshold_A
from uv_band import uv_rows


def main(stage):
    if stage == "uv":
        rows = uv_rows(64, 8, 10)
    elif stage == "zero":
        threshold, _, w = endpoint_data(128)
        rows = dict(
            mid=[dec(z[0]) for z in threshold],
            rad=[dec(z[1].upper() + R("1e-65")) for z in threshold],
            absA=[dec(z[2].upper()) for z in threshold],
            weight=dec(w.upper()),
        )
    else:
        ext = external_strip(Q=38, nmax=20)
        local = locality_strip(20)
        rows = []
        for n in range(1, 21):
            r = ext[n] + local[n - 1]
            rows.append(
                dict(
                    ell=n * 2,
                    mid=[dec(x.mid()) for x in r],
                    rad=[dec(x.rad().upper() + R("1e-65")) for x in r],
                    absA=[dec(x.upper()) for x in threshold_A(n * 2)],
                )
            )
    Path(stage + ".json").write_text(json.dumps(rows))


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
