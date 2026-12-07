"""Freeze the same nested candidate spaces for degree and discretization comparisons."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--degrees", nargs="+", type=int, required=True)
    parser.add_argument("--families", nargs="+", required=True)
    a = parser.parse_args()
    a.out.mkdir()
    data = {}
    for n in range(3, max(a.degrees) + 1):
        for side, s in [("lower", -1), ("upper", 1)]:
            for tag in a.families:
                p = Path(f"{tag}-{n}-{side}/result.json")
                if not p.is_file():
                    continue
                blob = p.read_bytes()
                r = json.loads(blob)
                assert r["N"] == n and r["side"] == s
                if r["solver"]["status"] not in ("Solved", "AlmostSolved"):
                    continue
                data[str(p)] = dict(
                    N=n, side=side, sha256=hashlib.sha256(blob).hexdigest()
                )

    def write(name, items):
        (a.out / name).write_text("".join(z + "\n" for z in items))

    for n in a.degrees:
        for side in ("lower", "upper"):
            lst = [k for k, r in data.items() if r["N"] <= n and r["side"] == side]
            assert any(data[k]["N"] == n for k in lst)
            write(f"{n}-{side}.lst", lst)
    write("all.lst", list(data))
    (a.out / "hashes.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
