"""Audit shared spatial weights without downloading models or adjusting quantizers."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from contrast_operand_lowering import KERNEL_X2, arithmetic, dot, exact
from learned_spatial_contrast_lowering import matrix, patches_and_weights, reference, spatial_terms
from learned_wan_receiver_admission import PROTOCOL, ROOT
from sana_preparation_cut import lineages, load_protocol
from shared_spatial_weight_bank import PLANE_BYTES, compare, control_trees, learned_bank, resources
from shared_spatial_weight_basis import BASIS, controls, direct, spatial, square
from spatial_receiver_issue_floor import study as receiver_issue_study


def sana_check():
    protocol = load_protocol()
    sources = lineages(protocol)
    checks = []
    for item in protocol["archives"]:
        for out, position, channels, patch, kernel, source_unit, weight_unit in patches_and_weights(
                item, protocol["patches"]):
            patches = tuple(matrix(patch[i:i + 16], 4) for i in range(0, len(patch), 16))
            raw = tuple(kernel[i:i + 9] for i in range(0, len(kernel), 9))
            shared = tuple(square(BASIS, weights) for weights in raw)
            recovered = tuple(direct(weights) for weights in shared)
            assert recovered == raw
            assert tuple(spatial(weights) for weights in shared) == tuple(square(KERNEL_X2, w) for w in raw)
            baseline = tuple(matrix(weights, 3) for weights in raw)
            reconstructed = tuple(matrix(weights, 3) for weights in recovered)
            truth = tuple(reference(patches, baseline, row) for row in range(2))
            outcomes = {}
            for mode in ("full", "winograd"):
                terms = tuple(spatial_terms(patches, baseline, row, mode) for row in range(2))
                assert tuple(exact(row) for row in terms) == truth
                recovered_terms = tuple(spatial_terms(patches, reconstructed, row, mode) for row in range(2))
                assert recovered_terms == terms
                outcomes[mode] = {}
                for bits in (8, 4):
                    estimates = tuple(arithmetic(t, 256, bits, 8, source_unit + weight_unit)["fp32"]
                                      for t in terms)
                    outcomes[mode][bits] = dict(values=estimates, error_squares=sum(
                        (value - ref)**2 for value, ref in zip(estimates, truth, strict=True)))
            checks.append(dict(operator=item["operator"], layer=sources[item["operator"]], output=out,
                               position=position, channels=channels, reference_energy=dot(truth, truth),
                               unit=source_unit + weight_unit - 2, outcomes=outcomes))
    assert len(checks) == 48
    return checks


def wan_check():
    spec = json.loads(PROTOCOL.read_bytes())
    reports = []
    for layer in sorted(set(layer for layer, _ in spec["pairs"])):
        path = f'{spec["weights"]}/layer{layer:03d}-weights.npz'
        data = (ROOT / path).read_bytes()
        assert sha256(data).hexdigest() == spec["files"][path]
        basis, aliases, exponent_span = learned_bank(data)
        reports.append(dict(layer=layer, coefficients=3 * 128 * 256, exponent_span=exponent_span,
                            uniform_bytes=sum(plane["uniform_bytes"] for plane in basis.values()),
                            lane_packed_lower_bytes=sum(plane["lane_packed_lower_bytes"] for plane in basis.values()),
                            basis_planes=[dict(frame=f, plane=p, **value) for (f, p), value in basis.items()],
                            corners=[dict(frame=f, plane=p, **value) for (f, p), value in aliases.items()],
                            profiles=compare(basis, aliases)))
    return reports


def generation_cases():
    cases = {}
    for kind, width in (("raw-to-winograd", 4), ("basis-to-winograd", 4), ("basis-to-direct", 3)):
        for name, ids in (("corner", (0,)), ("one-interior", (width + 1,)),
                          ("middle-row", tuple(range(width, 2 * width))), ("whole", tuple(range(width**2)))):
            cases[f"{kind}/{name}"] = [
                resources(kind, ids, [PLANE_BYTES] * 9, transpose) for transpose in (False, True)]
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    control_trees()
    checked = controls()
    print(f"{checked} common-lattice reconstructions passed", flush=True)
    data = dict(controls=checked, generation=generation_cases(), wan=wan_check(), sana=sana_check(),
                issue_floor=receiver_issue_study())
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode(), mtime=0))
    print("Three complete Wan N128 weight panels and 48 matched SANA fragments passed")


if __name__ == "__main__":
    main()
