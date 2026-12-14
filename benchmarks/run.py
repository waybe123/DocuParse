"""Execute from the repository root with experiment dependencies installed."""

import json
from pathlib import Path

from docuparse import command

if __name__ == "__main__":
    Path("benchmarks/summary.json").write_text(
        json.dumps(command("benchmark", annotate=True), indent=2, allow_nan=False),
        encoding="utf8",
    )
