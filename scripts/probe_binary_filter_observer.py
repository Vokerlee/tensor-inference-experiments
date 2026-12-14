"""Preserve complete native graphs and finite FP32 witnesses, not energy data."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess

from binary_filter_observer import FilterSpec
from filter_fraction_reference import CONTRACTS, Format, power


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def native_graph(name, precision, lower_power, bias):
    reference = Format(precision, bias)
    candidate = FilterSpec(precision, lower_power, bias)
    rows = []
    for word in range(reference.unit + 1):
        for mode in (0, 1):
            if (mode == 0 and word >= candidate.upper_word) or (
                mode == 1 and word <= candidate.lower_word
            ):
                continue
            state = candidate.initialize(word, mode)
            row = [word, mode, state.magnitude]
            for observation in (0, 1):
                result, result_mode = reference.step(word, mode, observation, lower_power)
                predicted = candidate.step(state, observation)
                row.extend([result, result_mode, predicted.magnitude, predicted.mode])
            rows.append(row)
    return dict(name=name, precision=precision, lower_power=lower_power, bias=bias, rows=rows)


def trace(reference, candidate, word, mode, observations):
    state = candidate.initialize(word, mode)
    rows = [[word, mode, state.magnitude, state.mode]]
    for observation in observations:
        word, mode = reference.step(word, mode, observation, candidate.lower_power)
        state = candidate.step(state, observation)
        rows.append([word, mode, state.magnitude, state.mode])
    return rows


def real_trace(value, mode, observations, lower_power):
    rows = [[str(value), mode]]
    for observation in observations:
        value = (value + observation) / 2
        if value <= power(-lower_power):
            mode = 0
        elif value >= Fraction(1, 2):
            mode = 1
        rows.append([str(value), mode])
    return rows


def fp32_witnesses():
    precision, lower_power, bias = 24, 3, 127
    reference = Format(precision, bias)
    candidate = FilterSpec(precision, lower_power, bias)
    representatives = []
    for magnitude in range(precision):
        value = Fraction(0) if magnitude == 0 else power(magnitude - precision)
        if magnitude == precision - 1:
            value = Fraction(3, 8)
        representatives.append([reference.rounded(value), 0])
    for magnitude in range(precision - lower_power + 1, precision + 1):
        representatives.append([reference.rounded(power(magnitude - precision)), 1])
    witnesses = []
    for left_index, left in enumerate(representatives):
        for right_index in range(left_index + 1, len(representatives)):
            right = representatives[right_index]
            if left[1] != right[1]:
                observations = []
            else:
                first = min(candidate.initialize(*left).magnitude, candidate.initialize(*right).magnitude)
                observations = [0] * first + [1] + [0] * (lower_power - 1)
            paths = [trace(reference, candidate, *initial, observations) for initial in (left, right)]
            real_paths = [real_trace(reference.value(initial[0]), initial[1], observations, lower_power)
                          for initial in (left, right)]
            witnesses.append(dict(pair=[left_index, right_index], observations=observations,
                                  paths=paths, real_paths=real_paths))
    return dict(precision=precision, lower_power=lower_power, bias=bias,
                representatives=representatives, witnesses=witnesses)


def alphabet_controls():
    controls = []
    for precision, bias in ((8, 127), (24, 127)):
        reference = Format(precision, bias)
        candidate = FilterSpec(precision, 3, bias)
        prefixes = [[1] + [0] * (precision - 2) + [1, 0],
                    [0, 1] + [0] * (precision - 3) + [1, 0]]
        paths = [trace(reference, candidate, 0, 0, prefix) for prefix in prefixes]
        tails = []
        for path in paths:
            word, mode = path[-1][:2]
            records = [[word, mode]]
            for observation in (Fraction(1, 4), Fraction(0)):
                word, mode = reference.step(word, mode, observation, 3)
                records.append([word, mode])
            tails.append(records)
        try:
            candidate.step(candidate.initialize(*paths[0][-1][:2]), Fraction(1, 4))
        except ValueError as error:
            refusal = str(error)
        else:
            raise AssertionError("Expanded alphabet must be refused")
        controls.append(dict(precision=precision, bias=bias, prefixes=prefixes,
                             paths=paths, tails=tails, refusal=refusal))
    reference = Format(24, 127)
    generator = []
    edges = [(0, 0, 0, 0, 0), (0, 0, 1, Fraction(1, 2), 1),
             (Fraction(1, 8), 0, Fraction(1, 8), Fraction(1, 8), 0),
             (Fraction(1, 8), 0, Fraction(7, 8), Fraction(1, 2), 1),
             (Fraction(1, 2), 1, 0, Fraction(1, 4), 1),
             (Fraction(1, 4), 1, Fraction(1, 4), Fraction(1, 4), 1),
             (Fraction(1, 4), 1, 0, Fraction(1, 8), 0)]
    for value, mode, observation, expected, expected_mode in edges:
        word = reference.rounded(Fraction(value))
        result = reference.step(word, mode, observation, 3)
        generator.append(dict(initial=[word, mode], observation=str(observation),
                              result=list(result), expected=[reference.rounded(Fraction(expected)), expected_mode]))
    word, mode = 0, 0
    rich = [[word, mode]]
    for observation in (1, 0, 0, Fraction(7, 8), 0, 0):
        word, mode = reference.step(word, mode, observation, 3)
        rich.append([word, mode])
    binary_six = []
    for observations in product((0, 1), repeat=6):
        word, mode = 0, 0
        path = [[word, mode]]
        for observation in observations:
            word, mode = reference.step(word, mode, observation, 3)
            path.append([word, mode])
        binary_six.append(dict(observations=observations, path=path))
    return dict(expansion=controls, generator=generator, rich_110110=rich, binary_six=binary_six)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    if len(args.protocol_sha256) != 64:
        raise ValueError("Require the frozen protocol SHA256")
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "graphs.json", {"contracts": [native_graph(*item) for item in CONTRACTS]})
    write_json(output / "fp32-witnesses.json", fp32_witnesses())
    write_json(output / "alphabet-controls.json", alphabet_controls())
    paths = ["scripts/binary_filter_observer.py", "scripts/filter_fraction_reference.py",
             "scripts/probe_binary_filter_observer.py", "scripts/audit_binary_filter_observer.py",
             "tests/test_binary_filter_observer.py", ".github/workflows/binary-filter-observer.yml",
             "scripts/research_log_capsule.py"]
    source = dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  protocol_sha256=args.protocol_sha256,
                  files={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in paths})
    write_json(output / "sources.json", source)
    print(json.dumps({"complete_graph_contracts": len(CONTRACTS), "output": str(output)}, sort_keys=True))


if __name__ == "__main__":
    main()
