"""python -m velib.run : audit, descriptive figures, experiments at 30 and 60 minutes."""

import json
import sys
from pathlib import Path

from velib.data import audit, grid, load
from velib.experiment import run
from velib.features import build

OUT = Path("results")


def main():
    OUT.mkdir(exist_ok=True)
    raw  = load()
    (OUT / "audit.json").write_text(json.dumps(audit(raw), indent=2))
    g    = grid(raw)

    horizons = [int(a) for a in sys.argv[1:]] or [30, 60]
    for h in horizons:
        run(build(g, h), h, OUT / f"h{h}")


if __name__ == "__main__":
    main()
