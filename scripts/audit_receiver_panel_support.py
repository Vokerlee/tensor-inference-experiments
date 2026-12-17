"""Audit exact structural observability across dense output panels."""

import argparse
import gzip
import json
from pathlib import Path

from causal_common_plane_gate import study as causal
from learned_receiver_panel_support import study as learned
from panel_placement_discriminators import serial_tradeoff
from receiver_panel_compaction import controls as compaction_controls
from receiver_panel_distance_bound import controls as distance_controls
from receiver_panel_support import controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    result = {"controls": controls(), "learned": learned(), "compaction_controls": compaction_controls(),
              "distance_controls": distance_controls()}
    result["placement"] = serial_tradeoff(result["learned"]["records"])
    result["causal"] = causal()
    target.mkdir(parents=True, exist_ok=False)
    (target / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(result, allow_nan=False).encode(), mtime=0))
    print("Verified", result["controls"]["basis_checks"], "receiver and plane checks.", flush=True)


if __name__ == "__main__":
    main()
