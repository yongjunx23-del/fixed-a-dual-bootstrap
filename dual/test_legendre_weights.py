"""Check the solver coordinates against the stored full-window kernel columns."""

import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from global_spectrum import R, gauss
from nested_smearing import columns, mass
from split_solve import Data


class LegendreWeightsTest(TestCase):
    def test_normalization_and_kernel_contraction(self):
        level = 2
        keys = columns(level)
        row = [(i + 1) * (i % 5 - 2) for i in range(len(keys))]
        fees = [0] * len(keys)
        tables = {
            "cells.json.gz": [],
            "massive.json.gz": [row],
        }
        with (
            patch("split_solve.uv_allowance", return_value=fees),
            patch("split_solve.load", side_effect=lambda path: tables[path.name]),
            patch.object(Path, "read_text", return_value=json.dumps({"massive": fees, "spin": fees})),
            patch.object(Path, "glob", return_value=[]),
            patch.dict("os.environ", {"SPLIT_STRIP_FILE": "", "SPLIT_POLICY": "full_only"}),
        ):
            data = Data(level, [], external_degree=2, locality_degree=1)

        point = [R(i % 11 - 5) / 7 for i in range(len(data.free))]
        offset, reduced = data.reduced(list(map(R, row)))
        for side in (-1, 1):
            trial = data.legendre_weights(point, side)
            bank = data.kernel_weights(trial)
            self.assertLess(abs(mass(level, bank) - side), R("1e-60"))
            contraction = sum(value * c for value, c in zip(row, bank))
            model_value = side * offset + sum(value * point[i] for i, value in reduced.items())
            self.assertLess(abs(contraction - model_value), R("1e-60"))
            for spin in range(level + 1):
                modes = [(i, k) for i, (kind, _, k, j) in enumerate(keys)
                         if kind == "full_W" and j == spin]
                for q, _ in gauss(6):
                    x = 2 * q - 1
                    direct = sum(trial[i] * x.legendre_p(k) for i, k in modes)
                    replay = sum(bank[i] * x.jacobi_p(k, 0, 1) for i, k in modes)
                    self.assertLess(abs(direct - replay), R("1e-60"))
