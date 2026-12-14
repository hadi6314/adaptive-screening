"""Copy Stage 1's fixed county schedules at the Stage 2 allocation settings into the package, for
the warm start of the learned allocation policies (``voa.rl.warmstart``).

    python scripts/stage1_fixed_schedules.py ALLOCATION_MAP.json

ALLOCATION_MAP.json is an output of ``scripts/allocation_map.py``; Stage 2 uses Stage 1's cluster
run of 6 December 2026. Writes ``src/voa/data/stage1_fixed_schedules.json``: for each setting of
``voa.rl.settings.ALLOC`` and every price of that run, the fixed schedule's level indices (weeks x
counties; ``allocmap.LEVELS``), with the source file's name and SHA-256.
"""

import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voa import allocmap  # noqa: E402
from voa.rl.settings import ALLOC  # noqa: E402

OUT = ROOT / "src" / "voa" / "data" / "stage1_fixed_schedules.json"


def dump(payload: dict) -> str:
    """JSON with one schedule per line, so that the file's diffs stay readable."""
    head = json.dumps({k: v for k, v in payload.items() if k != "schedules"}, separators=(",", ":"))
    blocks = []
    for sid, by_price in payload["schedules"].items():
        rows = [f"{json.dumps(p)}:{json.dumps(lv, separators=(',', ':'))}" for p, lv in by_price.items()]
        blocks.append(f"{json.dumps(sid)}:{{\n" + ",\n".join(rows) + "}")
    text = head[:-1] + ',"schedules":{\n' + ",\n".join(blocks) + "}}\n"
    if json.loads(text) != payload:
        raise AssertionError("the data file does not read back as written")
    return text


def main(path: str):
    raw = pathlib.Path(path).read_bytes()
    am = json.loads(raw)
    if not am.get("complete"):
        raise SystemExit("the allocation map run is not complete")
    schedules = {}
    for sid in sorted(ALLOC.values()):
        rows = sorted((r for r in am["results"] if r["setting"] == sid), key=lambda r: r["price"])
        if not rows:
            raise SystemExit(f"setting {sid} missing")
        schedules[sid] = {repr(float(r["price"])): r["schedules"]["fixed"] for r in rows}
    payload = {"source": pathlib.Path(path).name, "sha256": hashlib.sha256(raw).hexdigest(),
               "levels": allocmap.LEVELS.tolist(), "settings": {k: v for k, v in sorted(ALLOC.items())},
               "schedules": schedules}
    OUT.write_text(dump(payload))
    print(f"wrote {OUT.relative_to(ROOT)}: {sum(len(v) for v in schedules.values())} schedules")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
