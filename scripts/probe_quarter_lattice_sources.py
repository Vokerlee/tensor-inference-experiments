"""Check shared integer queries against direct quantization on frozen sources.

The reference executes both graphs to verify equality. It is not a measured
single-decode hardware pipeline, physical packing or an energy experiment.
"""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from audit_lowbit_extension_vision import historical_sources
from experiment_evidence import save_report, source_provenance
from integer_microscale_source import POLICY, encode as direct_encode
from lattice_format_selection import decision
from probe_lowbit_extension_vision import disk_guard
from probe_microscale_sources import SOURCES as OLD_SOURCES, source_groups
from quarter_lattice_source import encode, queries


ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "quarter_lattice_source.py",
            "lattice_format_selection.py",
            *OLD_SOURCES,
        )
    )
)


def check_group(source, parent):
    shape = source.shape
    flat = source.reshape(-1, shape[-1])
    direct4 = direct_encode(flat, outputs=1, policy=POLICY)
    direct5 = direct_encode(flat, outputs=1, policy="uniform5")
    assert (
        array_identity(direct4.codes) == parent["cases"][POLICY]["identities"]["codes"]
    )
    e = direct4.exponents[:, 0].reshape(shape[:-1])
    carrier = encode(source, e)
    result = queries(carrier)
    a = direct4.codes[:, 0, : shape[-1]].reshape(shape)
    q5 = direct5.codes[:, 0, : shape[-1]].reshape(shape)
    r = np.rint(np.ldexp(source.astype(np.float64), -e[..., None])).astype(np.int16)
    for left, right in [(result.fp4, a), (result.pot5, q5), (result.reference8, r)]:
        np.testing.assert_array_equal(left, right)
    modes = {}
    for certified in (False, True):
        direct = decision(r, a, 8 * q5.astype(np.int16), certified=certified)
        shared = decision(
            result.reference8,
            result.fp4,
            8 * result.pot5.astype(np.int16),
            certified=certified,
        )
        for left, right in zip(direct, shared, strict=True):
            np.testing.assert_array_equal(left, right)
        modes["certified" if certified else "proxy"] = dict(
            selected_fp4_groups=int(shared[0].sum()),
            selected_identity=array_identity(shared[0]),
            delta_identity=array_identity(shared[1]),
            margin_identity=array_identity(shared[2]),
        )
    return dict(
        shape=list(shape),
        source_identity=array_identity(source),
        source_values=source.size,
        source_rows=e.size,
        source_bases=array_identity(e),
        carrier_identity=array_identity(carrier),
        fp4_codes=array_identity(result.fp4),
        pot5_codes=array_identity(result.pot5),
        reference8_codes=array_identity(result.reference8),
        modes=modes,
        passed=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    disk_guard()
    torch.set_num_threads(2)
    parent = json.loads(args.parent.read_text())
    if parent["status"] != "complete" or len(parent["entries"]) != 336:
        raise ValueError("complete fixed336-entry microscale source parent required")
    historical_sources(ROOT, parent)
    provenance = source_provenance(ROOT, SOURCES)
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        parent_report=str(args.parent.resolve().relative_to(ROOT)),
        parent_report_sha256=digest(args.parent),
        entries=[],
        limitations=[
            "Bitwise query equality on frozen sources, not a changed-network task run or measured hardware pipeline. Source ranges and carrier constants have explicit domain restrictions.",
            "The reference executes direct and shared graphs for verification. One bit decode plus integer queries is an eligible service decomposition, not3x measured speed or energy. Final two-candidate scoring, ROM, storage, ports and clocks are still costs.",
            "NumPy INT16 carriers are not packed10-bit transactions. A carrier preserves specified half-integer queries, not original values for arbitrary VPU/transform consumers. No new rounding principle is claimed.",
        ],
    )
    for index, old in enumerate(parent["entries"]):
        groups = [
            check_group(source, original)
            for source, original in zip(
                source_groups(ROOT, old), old["groups"], strict=True
            )
        ]
        identity = {
            key: value
            for key, value in old.items()
            if key not in ("groups", "arrays", "arrays_sha256")
        }
        report["entries"].append(dict(**identity, groups=groups))
        if (index + 1) % 24 == 0:
            save_report(output / "report.json", report)
            print(json.dumps(dict(completed=index + 1)), flush=True)
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
