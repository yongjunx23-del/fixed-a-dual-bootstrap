import unittest
import json
from pathlib import Path
from unittest.mock import patch
from chebyshev_cells import boundaries
from nested_smearing import columns
from split_bank import energy, velocity
from split_solve import Data
from global_spectrum import R, al, s0


class ChebyshevCells(unittest.TestCase):
    def test_subdivision(self):
        for n in [4, 16, 256]:
            first = boundaries(n)
            finer = boundaries(2 * n)
            self.assertEqual(len(first), n + 1)
            self.assertTrue(all(a < b for a, b in zip(first, first[1:])))
            self.assertTrue(all(a.overlaps(b) for a, b in zip(first, finer[::2])))
            self.assertTrue(first[n // 2].overlaps(velocity(-3 * al / s0)))
            self.assertGreater(energy(first[-2]), -3 * al / s0)
            self.assertEqual(first[0], 0)
            self.assertEqual(first[-1], 1)

    def test_invalid_count(self):
        for n in [0, 2, 12]:
            with self.assertRaises(ValueError):
                boundaries(n)

    def test_large_cell_sign_reserve(self):
        zeros = [0] * len(columns(1))
        row = [1, *zeros[1:]]
        tables = {"cells.json.gz": [], "massive.json.gz": [row, zeros]}
        pay = {"grid": "two_panel_chebyshev", "massive": zeros, "spin": zeros}
        with (
            patch("split_solve.uv_allowance", return_value=zeros),
            patch("split_solve.load", side_effect=lambda path: tables[path.name]),
            patch.object(Path, "read_text", return_value=json.dumps(pay)),
            patch.object(Path, "glob", return_value=[]),
            patch.dict("os.environ", {"SPLIT_STRIP_FILE": ""}, clear=True),
        ):
            data = Data(1, [])
        self.assertGreater(data.margin[0], 1e-11)
        self.assertEqual(data.margin[1], 0)
