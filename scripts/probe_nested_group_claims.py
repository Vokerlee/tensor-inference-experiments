"""Preserve every source, grouped trajectory, readout and probe-control case."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from nested_group_claims import accounting, execute, fixture, readout


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_SHA256 = "3045287f46ba07add59866af2e6e5b6106bb2df6ca0111162f70b1de107879ec"
SOURCE_FILES = (
    "scripts/nested_group_claims.py", "scripts/probe_nested_group_claims.py",
    "scripts/audit_nested_group_claims.py", "tests/test_nested_group_claims.py",
    ".github/workflows/nested-group-claims.yml", "scripts/research_log_capsule.py",
)


def collect(levels=range(1, 8)):
    sources, trajectories, claims, probes = [], [], [], []
    for level in levels:
        source = fixture(level)
        sources.append(source)
        rows = [execute(source, j) for j in range(level + 1)]
        trajectories.extend(rows)
        for mask in range(1 << (level + 1)):
            signs = [1 if mask & (1 << j) else -1 for j in range(level + 1)]
            outcomes = [readout(row, signs) for row in rows]
            claims.append(dict(level=level, mask=mask, signs=signs,
                               coefficients=[signs[r] - signs[r + 1] for r in range(level)],
                               outcomes=outcomes))
            probes.append(dict(level=level, mask=mask, **accounting(level, signs)))
    return sources, trajectories, claims, probes


def statistics(sources, trajectories, claims, probes):
    return dict(
        source_families=len(sources), models=len(trajectories),
        active_output_traces=sum(len(t["columns"]) for t in trajectories),
        group_updates=sum(len(c["groups"]) for t in trajectories for c in t["columns"]),
        complete_output_words=sum(len(t["outputs"]) for t in trajectories),
        claim_words=len(claims), readouts=sum(len(c["outcomes"]) for c in claims),
        constant_claims=sum(p["claim_calls"] == 0 for p in probes),
        nonconstant_claims=sum(p["claim_calls"] == 1 for p in probes),
        endpoint_agreement_failures=sum(
            c["outcomes"][0]["positive"] == c["outcomes"][-1]["positive"]
            and any(o["positive"] != c["outcomes"][0]["positive"] for o in c["outcomes"])
            for c in claims),
    )


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    sources, trajectories, claims, probes = collect()
    (output / "sources.json").write_text(json.dumps(sources, separators=(",", ":")) + "\n")
    write_lines(output / "trajectories.jsonl", trajectories)
    write_lines(output / "claims.jsonl", claims)
    (output / "probes.json").write_text(json.dumps(probes, separators=(",", ":")) + "\n")
    report = dict(
        source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
        source_files={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES},
        protocol_sha256=PROTOCOL_SHA256, **statistics(sources, trajectories, claims, probes),
        scope="finite normal-BF16 source / exact grouped products / specified FP32 RNE / exact scalar readouts",
        hardware_measurement=False, general_proof_executed=False,
        full_service_optimality_established=False,
        note="Call counts do not price variable K, preload, gating, partial returns, cycles or energy.",
    )
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
