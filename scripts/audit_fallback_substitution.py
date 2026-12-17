"""Replay monotone exact-fallback envelopes and receiver-safe choices."""

import argparse
import gzip
import json
from pathlib import Path

from fallback_substitution import controls
from receiver_safe_fallback_masks import study
from reported_receiver_masks import study as reported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    results = {"controls": controls(), "receivers": study()}
    results["reported"] = reported(results["receivers"])
    target.mkdir(parents=True, exist_ok=False)
    (target / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(results, allow_nan=False).encode(), mtime=0))
    print({key: value for key, value in results["controls"].items() if key != "witness"}, flush=True)


if __name__ == "__main__":
    main()
