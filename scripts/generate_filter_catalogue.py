"""Write a source-bound exact short-filter catalogue to a fresh JSON file."""

import argparse
import json
from pathlib import Path

from experiment_evidence import source_provenance
from filter_catalogue import generate

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, [
        "array_evidence_audit.py", "experiment_evidence.py",
        "filter_catalogue.py", "generate_filter_catalogue.py",
    ])
    result = dict(**generate(), **provenance)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(dict(status="complete", algorithms=len(result["algorithms"]))))


if __name__ == "__main__":
    main()
