"""Pack complete high-spin bank once for repeated coefficient searches."""

import json
import sys
from pathlib import Path
import numpy as np


def pack(root):
    meta = json.loads((root / "batch-0.json").read_text())
    files = sorted(root.glob("*.npz"))
    assert (
        len(files) == meta["nodes"]
        and len(list(root.glob("batch-*.json"))) == meta["shards"]
    )
    folder = root / "packed-rows"
    folder.mkdir()
    counts = []
    for p in files:
        with np.load(p) as z:
            counts.append(len(z["ell"]))
    with np.load(files[0]) as z:
        d = z["b"].shape[1]
    b = np.lib.format.open_memmap(
        folder / "b.npy", mode="w+", dtype="f8", shape=(sum(counts), d)
    )
    ell = np.empty(sum(counts), dtype="i4")
    off = 0
    for p, k in zip(files, counts):
        with np.load(p) as z:
            b[off : off + k] = z["b"]
            ell[off : off + k] = z["ell"]
            off += k
    b.flush()
    np.save(folder / "ell.npy", ell)
    (folder / "manifest.json").write_text(
        json.dumps(dict(rows=off, columns=d, grid=meta))
    )


def spin_rows(root, minimum=40):
    folder = root / "packed-rows"
    if (folder / "manifest.json").is_file():
        b = np.load(folder / "b.npy", mmap_mode="r")
        ell = np.load(folder / "ell.npy", mmap_mode="r")
        for start in range(0, len(ell), 1024):
            s = slice(start, start + 1024)
            yield b[s][ell[s] >= minimum]
    else:
        meta = json.loads((root / "batch-0.json").read_text())
        files = sorted(root.glob("*.npz"))
        assert (
            len(files) == meta["nodes"]
            and len(list(root.glob("batch-*.json"))) == meta["shards"]
        )
        for p in files:
            with np.load(p) as z:
                ell = z["ell"]
                if np.any(ell >= minimum):
                    yield z["b"][ell >= minimum]


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
