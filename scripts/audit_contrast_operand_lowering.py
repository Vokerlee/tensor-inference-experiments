"""Validate common graph readouts before comparing their physical lowering."""

import argparse
import gzip
import json
from pathlib import Path

from contrast_operand_lowering import controls
from contrast_operand_error_bound import controls as range_controls
from contrast_feeder_schedule import study as feeder
from contrast_retained_weights import study as retained
from learned_spatial_contrast_lowering import study as spatial
from learned_temporal_contrast_lowering import study as learned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    result = {"controls": controls(), "learned": learned(), "feeder": feeder(), "spatial": spatial()}
    result["retained"] = retained(result["feeder"])
    result["range_controls"] = range_controls()
    target.mkdir(parents=True, exist_ok=False)
    (target / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(result, allow_nan=False).encode(), mtime=0))
    print("Verified", result["controls"], "bilinear and finite-arithmetic cases.", flush=True)


if __name__ == "__main__":
    main()
