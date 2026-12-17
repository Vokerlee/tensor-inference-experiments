"""Audit partial coordinate acquisition before the native LTX RMSNorm cut."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from math import fsum, isclose
from pathlib import Path

from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, SCHEMES
from ltx_norm2_lowering_comparison import EPSILON, compare, energy, load_norm_operator, norm_sources
from normalized_coordinate_repair import Observed, gap_at, unit_norm_gain


FACTORS = (1., 1.25)
DIVISORS = (128, 192, 256)
GAINS = (1., 255/256, 257/256, 254/256, 258/256)


def dot(a, b):
    return fsum(x*y for x, y in zip(a, b, strict=True))


def select(candidate):
    channels = len(candidate)
    assert channels >= 128
    panels = [tuple(range(i, min(i+128, channels))) for i in range(0, channels, 128)]
    highest_energy = max(panels, key=lambda inds: fsum(candidate[i]**2 for i in inds))
    magnitude = tuple(sorted(range(channels), key=lambda i: (-abs(candidate[i]), i))[:32])
    covering = sorted({i//128 for i in magnitude})
    return {
        "none": (),
        "first4": tuple(range(4)),
        "first16": tuple(range(16)),
        "first32": tuple(range(32)),
        "first64": tuple(range(64)),
        "spread32": tuple(i*channels//32 for i in range(32)),
        "magnitude32": magnitude,
        "first128": panels[0],
        "energy128": highest_energy,
        "cover32": tuple(i for index in covering for i in panels[index]),
    }


def controls():
    checked = 0
    for known_y, known_r, unseen_length, radius, tolerance in product(
            (1., 3., 5.), (1., 2.), (2., 4.), (0., .25, 1.), (1/8, 1/2)):
        observed = Observed(3, 1/30, known_r**2, unseen_length**2, radius**2, 2)
        bound = observed.gap(known_y**2, known_y*known_r, tolerance**2)
        y = (known_y, unseen_length, 0.)
        worst = -4.
        for i in range(-400, 401):
            axial = i*radius/400
            tail = max(0., radius**2-axial**2)**.5
            r = (known_r, unseen_length + axial, tail)
            regularizer = observed.channels*observed.epsilon
            a, b = energy(r)+regularizer, energy(y)+regularizer
            value = gap_at(a, b, dot(r, y), regularizer, tolerance**2)
            assert bound + 2e-14 >= value
            worst = max(worst, value)
            checked += 1
        assert bound - worst < 2e-6
    # Pure gain error is nearly invisible. Repairing only the first coordinate
    # can force a directional mismatch after the normalization.
    r, y = (1., 1., 1.), (2., 2., 2.)
    _, unchanged, _, _ = compare(r, y)
    _, repaired, _, _ = compare(r, (1., 2., 2.))
    assert unchanged < 1e-14 and repaired > .1
    checked += 1
    # Compare the closed form minimax gain with every point on a discrete
    # gain grid. The positive-epsilon evaluator tends to the same optimum.
    for known_sq, unseen_sq, radius_sq in product((.25, 1., 25.), (1., 4.), (.01, .3, .9)):
        gain = unit_norm_gain(known_sq, unseen_sq, radius_sq)
        control = Observed(3, 1e-14, known_sq, unseen_sq, radius_sq, 2)
        optimum = control.gap(gain**2*known_sq, gain*known_sq, 0.)
        for k in range(1, 1501):
            other = k/500
            assert optimum <= control.gap(other**2*known_sq, other*known_sq, 0.) + 2e-13
            checked += 1
    return checked


def site(reference, candidate, divisors=DIVISORS, epsilon=EPSILON):
    channels = len(candidate)
    assert epsilon == EPSILON
    regularizer = channels*epsilon
    signal, error, _, _ = compare(reference, candidate)
    reference_sq = energy(reference)
    candidate_sq = energy(candidate)
    cross = dot(reference, candidate)
    full_error_sq = fsum((x-y)**2 for x, y in zip(reference, candidate, strict=True))
    decisions = {}
    worsened = {}
    for probe, indices in select(candidate).items():
        rr = fsum(reference[i]**2 for i in indices)
        yy = fsum(candidate[i]**2 for i in indices)
        xy = fsum(reference[i]*candidate[i] for i in indices)
        known_error_sq = fsum((reference[i]-candidate[i])**2 for i in indices)
        unseen_y = max(0., candidate_sq-yy) if channels > len(indices) else 0.
        known_actions = {"keep": (yy, xy)}
        if indices:
            known_actions.update({f"gain:{gain}": (rr*gain**2, rr*gain) for gain in GAINS})
            observed_indices = set(indices)
            _, repaired, _, _ = compare(
                reference, [reference[i] if i in observed_indices else v for i, v in enumerate(candidate)])
            predicted = gap_at(reference_sq+regularizer, rr+unseen_y+regularizer,
                               cross-xy+rr, regularizer, 0.)*channels
            assert isclose(predicted, repaired, abs_tol=4e-12)
            worsened[probe] = int(repaired > error + 1e-12)
        for factor, divisor in product(FACTORS, divisors):
            radius_sq = (max(0., (factor**2*full_error_sq)*(1+1e-12)-known_error_sq)
                         if channels > len(indices) else 0.)
            observed = Observed(channels, epsilon, rr, unseen_y, radius_sq, channels-len(indices))
            options = known_actions.copy()
            if indices:
                gain = round(unit_norm_gain(rr, unseen_y, radius_sq)*4096)/4096
                options["gain:cone"] = (rr*gain**2, rr*gain)
            tolerance_sq = 1 / divisor**2
            choices = {
                name: (observed.gap(a, b, tolerance_sq),
                       gap_at(reference_sq+regularizer, a+unseen_y+regularizer,
                              cross-xy+b, regularizer, tolerance_sq))
                for name, (a, b) in options.items()
            }
            assert abs(choices["keep"][1]*channels - (error-tolerance_sq*signal)) < 4e-12
            assert all(bound + 2e-13 >= actual for bound, actual in choices.values())
            key = f"{probe}/{factor}/{divisor}"
            keep = choices["keep"]
            repair = choices.get("gain:1.0", keep)
            adaptive = min(choices, key=lambda name: choices[name][0])
            decisions[key] = (keep, repair, choices[adaptive], adaptive)
    return decisions, worsened, signal, error


def study():
    report_source = (ARCHIVE / CAPTURE / "report.json.gz").read_bytes()
    manifest = json.loads((ARCHIVE / "index.json").read_bytes())
    original = next(row for row in manifest["files"]
                    if row["archive"] == f"{CAPTURE}/report.json.gz")
    report_digest = sha256(report_source).hexdigest()
    assert (original["archive_bytes"], original["archive_sha256"]) == (len(report_source), report_digest)
    payload = gzip.decompress(report_source)
    assert (original["payload_bytes"], original["payload_sha256"]) == (len(payload), sha256(payload).hexdigest())
    report = json.loads(payload)
    identities, provenance = norm_sources(report)
    outcomes = []
    summary = Counter()
    for operator in report["operators"]:
        if not operator["layer"].endswith(".conv1.conv"):
            continue
        shape, reference, candidates = load_norm_operator(operator, identities)
        regions, channels = shape[:2]
        width = 32*channels
        for region in range(regions):
            start = region*width
            realized = {}
            rows = {}
            for route in SCHEMES:
                candidate_rows = [candidates[route][start+position:start+width:32]
                                  for position in range(32)]
                cells = [site(reference[start+position:start+width:32], candidate)
                         for position, candidate in enumerate(candidate_rows)]
                panels = Counter()
                for candidate in candidate_rows:
                    for probe, indices in select(candidate).items():
                        panels[probe] += len({i//128 for i in indices})
                signals, errors = zip(*[(signal, error) for _, _, signal, error in cells], strict=True)
                realized[route] = (fsum(signals), fsum(errors))
                totals = {}
                for key in cells[0][0]:
                    groups = [decisions[key] for decisions, _, _, _ in cells]
                    pairs = [tuple(channels*fsum(values) for values in zip(*columns, strict=True))
                             for columns in zip(*(group[:3] for group in groups), strict=True)]
                    labels = ("keep", "repair", "best")
                    for label, (bound, actual) in zip(labels, pairs, strict=True):
                        assert bound > -1e-9 or actual <= 1e-9
                        summary[f"{route}/{key}/{label}/certified"] += int(bound < -1e-9)
                        summary[f"{route}/{key}/{label}/realized"] += int(actual <= 0)
                    totals[key] = dict(zip(labels, pairs, strict=True)) | {
                        "adaptive": Counter(group[3] for group in groups)
                    }
                worsened = Counter()
                for _, counts, _, _ in cells:
                    worsened.update(counts)
                rows[route] = dict(metrics=totals, worsened=worsened, fixed_panels=panels)
            outcomes.append(dict(operator=operator["operator"], region=region, channels=channels,
                                 routes=rows, actual=realized))
    assert len(outcomes) == 105 and len({item["operator"] for item in outcomes}) == 20
    return dict(records=outcomes, totals=summary, provenance=provenance | {"ledger": report_digest})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    result = study() | {"controls": checks}
    args.output.resolve().relative_to(Path.cwd()/"results")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"report.json.gz").write_bytes(
        gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print(f"Checked {checks} independent controls and {len(result['records'])} paired LTX regions.", flush=True)


if __name__ == "__main__":
    main()
