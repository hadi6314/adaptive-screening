"""Unpack the cluster runs' raw outputs (raw_inputs/*.json.xz) and check them against raw_inputs/MANIFEST.csv.

Every table in source_data/ is rebuilt from these files by the scripts listed in README.md ("Reproducing the
results"); the learned policies' trained weights are inside the three rl_map files (each result's "weights"). A file
whose compressed form exceeds 25 MB is stored in parts (MANIFEST column "parts": <packaged_as>.part0, .part1, ...),
joined here before its hash is checked. Writes the JSON files to raw_inputs/json/ (or OUT_DIR) and stops at the first
file whose SHA-256 differs from the manifest.
Standard library only:

    python analysis/unpack_raw_inputs.py [OUT_DIR]
"""

from __future__ import annotations

import csv
import hashlib
import lzma
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent.parent
RAW = HERE / "raw_inputs"


def main(argv):
    out = pathlib.Path(argv[1]) if len(argv) > 1 else RAW / "json"
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(RAW / "MANIFEST.csv")))
    for r in rows:
        n = int(r.get("parts") or 1)   # files over 25 MB are stored as parts: <packaged_as>.part0, .part1, ...
        packed = ((RAW / r["packaged_as"]).read_bytes() if n == 1
                  else b"".join((RAW / f"{r['packaged_as']}.part{i}").read_bytes() for i in range(n)))
        if hashlib.sha256(packed).hexdigest() != r["packaged_sha256"]:
            raise SystemExit(f"{r['packaged_as']}: packaged file differs from the manifest")
        data = lzma.decompress(packed)
        if hashlib.sha256(data).hexdigest() != r["sha256"] or len(data) != int(r["bytes"]):
            raise SystemExit(f"{r['file']}: unpacked file differs from the manifest")
        (out / r["file"]).write_bytes(data)
        print(f"ok  {r['file'][:72]}")
    print(f"{len(rows)} files in {out}")


if __name__ == "__main__":
    main(sys.argv)
