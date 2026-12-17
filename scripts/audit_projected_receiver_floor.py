"""Audit signed projected floors before they become precision decisions."""

import argparse
import gzip
import json
from pathlib import Path

from convolution_projected_receiver_floor import study as convolution
from learned_projected_receiver_floor import measured_source, rank_one_study, study as learned
from projected_receiver_service import study as service
from projected_receiver_floor import check_controls
from rank_one_receiver_error import controls as rank_controls
from receiver_bound_improvement_frontier import study as frontier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    measured = measured_source()
    results = {"controls": check_controls(), "learned": learned(measured), "convolution": convolution()}
    results["rank_one"] = dict(controls=rank_controls(), learned=rank_one_study(measured))
    results["service"] = service(results["learned"], results["rank_one"]["learned"])
    results["frontier"] = frontier(measured)
    target.mkdir(parents=True, exist_ok=False)
    (target / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(results, allow_nan=False).encode(), mtime=0))
    print({k: v for k, v in results["controls"].items() if k != "witness"}, flush=True)


if __name__ == "__main__":
    main()
