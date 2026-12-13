"""Independent integer replay of every graph, source, cut and laminar family."""

import argparse
import copy
import csv
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product, zip_longest
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VALUES = (F(253, 4), F(127, 2), F(255, 4))
STATES = tuple(product(range(3), repeat=4))
MASKS = tuple(range(1, 16))
SCOPES = tuple(tuple(i for i in range(4) if mask >> i & 1) for mask in MASKS)


def load(path):
    return json.loads(path.read_text())


def encode(source, q=127, tolerance=F(3, 8)):
    values = tuple(map(F, source))
    nums = [x * 16 for x in values]
    assert all(x.denominator == 1 for x in nums)
    nums = [x.numerator for x in nums]
    def covered(k):
        return all(abs(x) <= q << k if k >= 0 else abs(x) << -k <= q for x in nums)
    if not any(nums):
        header, decoded = None, nums
    else:
        k = max(abs(x).bit_length() for x in nums) - q.bit_length()
        while not covered(k):
            k += 1
        while covered(k - 1):
            k -= 1
        header, decoded = k - 4, []
        for value in nums:
            if k < 0:
                decoded.append(value)
                continue
            step = 1 << k
            code, residue = divmod(abs(value), step)
            if 2 * residue > step or (2 * residue == step and code % 2):
                code += 1
            decoded.append(code * step * (-1 if value < 0 else 1))
    error = F(max(abs(x - y) for x, y in zip(nums, decoded, strict=True)), 16)
    return dict(source=list(map(str, values)), header=header, decoded=[str(F(x, 16)) for x in decoded],
                error=str(error), failure=error > tolerance)


def word(bits, fraction_bits, exponent_bits=8):
    fraction = bits & ((1 << fraction_bits) - 1)
    exponent = bits >> fraction_bits & ((1 << exponent_bits) - 1)
    sign = -1 if bits >> (fraction_bits + exponent_bits) else 1
    assert exponent not in (0, (1 << exponent_bits) - 1)
    return sign * F((1 << fraction_bits) + fraction) * F(2) ** (exponent - 127 - fraction_bits)


def inputs(binding):
    assert binding == dict(levels=list(map(str, VALUES)), bf16_words=["427d", "427e", "427f"],
                           bracket_words=["427c", "4280"], states=[list(s) for s in STATES],
                           scopes=[list(s) for s in SCOPES], q=127, tolerance="3/8",
                           cost=dict(low=1, increment=1, overhead="1/2"), family_candidates=32768)
    assert [word(bits, 7) for bits in range(0x427d, 0x4280)] == list(VALUES)
    assert word(0x427c, 7) < VALUES[0] and word(0x4280, 7) > VALUES[-1]
    assert [word(bits, 7) for bits in range(0x42fe, 0x4301)] == [F(127), F(255, 2), F(128)]


def actions(table):
    expected, lookup = [], {}
    for pair in combinations(range(4), 2):
        for a, b in product(range(3), repeat=2):
            for kind, anchor in enumerate((F(1, 2), F(64))):
                row = encode((anchor, VALUES[a], VALUES[b]))
                lookup[pair, a, b, kind] = len(expected)
                expected.append(dict(pair=list(pair), digits=[a, b], kind=kind, encoding=row))
    assert table["edges"] == expected and len(expected) == 108
    subsets = [[encode(tuple(VALUES[state[i]] for i in scope)) for scope in SCOPES] for state in STATES]
    assert table["subsets"] == subsets
    flags = [sum(int(row["failure"]) << i for i, row in enumerate(rows)) for rows in subsets]
    return expected, lookup, flags


def check_graph(record, specification, actual, lookup):
    n, mask = specification
    pairs = tuple(combinations(range(n), 2))
    edges = [pair for index, pair in enumerate(pairs) if mask >> index & 1]
    assert record["n"] == n and record["mask"] == mask and record["edges"] == list(map(list, edges))
    def crossing(labels):
        return len([pair for pair in edges if labels[pair[0]] != labels[pair[1]]])
    cuts = [[list(bits), crossing(bits)] for bits in product(range(2), repeat=n)]
    assert record["cuts"] == cuts
    truth = []
    for state in product(range(3), repeat=n):
        refs = [lookup[pair, state[pair[0]], state[pair[1]], kind] for pair in edges for kind in (0, 1)]
        flags = [actual[i]["encoding"]["failure"] for i in refs]
        score = sum(flags)
        labels = [int(x == 2) for x in state]
        bound = len(edges) + crossing(labels)
        assert score <= bound and (0 in state or score == bound)
        truth.append(dict(digits=list(state), action_refs=refs, failure_mask=sum(int(x) << i for i, x in enumerate(flags)),
                          fallbacks=score, labels=labels, normalized_upper=bound,
                          difference=str(F(1, 2) + score - 2 * len(edges))))
    assert record["sources"] == truth
    maximum_cut = max(x[1] for x in cuts)
    maximum = max(x["fallbacks"] for x in truth)
    assert maximum == len(edges) + maximum_cut == record["maximum"]
    assert record["maximum_cut"] == maximum_cut and record["real_fallbacks"] == 2 * len(edges)
    colourable = any(score == len(edges) for _, score in cuts)
    assert record["bipartite"] == colourable == (maximum == 2 * len(edges))
    upper = F(1, 2) if colourable else F(-1, 2)
    assert F(record["comparison_upper"]) == upper
    assert max(F(x["difference"]) for x in truth) <= upper
    if edges:
        assert 6 * len(edges) <= 4 * maximum
    return len(truth), len(cuts), int(not colourable)


def admissible_families():
    for family in range(1 << 15):
        scopes = [mask for i, mask in enumerate(MASKS) if family >> i & 1]
        if all((a & b) in (0, a, b) for a, b in combinations(scopes, 2)):
            yield family


def check_family(row, family, flags):
    assert int(row["family"]) == family
    possible = 0
    for flag in flags:
        possible |= flag & family
    uncertain = [i for i in range(15) if possible >> i & 1]
    minimal = [i for i in uncertain if not any(j != i and MASKS[j] & MASKS[i] == MASKS[j] for j in uncertain)]
    expected = [0] * 4
    for index in minimal:
        first = next(j for j, flag in enumerate(flags) if flag >> index & 1)
        for coordinate in SCOPES[index]:
            expected[coordinate] = STATES[first][coordinate]
    witness = STATES.index(tuple(expected))
    assert int(row["possible"]) == possible and int(row["minimal"]) == sum(1 << i for i in minimal)
    assert int(row["witness"]) == witness and flags[witness] & family == possible
    costs = [(flag & family).bit_count() for flag in flags]
    assert int(row["maximum"]) == max(costs) == possible.bit_count()
    assert row["cost_hex"] == "".join(format(value, "x") for value in costs)


def check_controls(control):
    inverse = [dict(z=str(z), child=encode((z,), 63, F(3, 4)), parent=encode((F(1), z), 127, F(3, 4)))
               for z in (F(127), F(255, 2), F(128))]
    assert control["inversion"] == inverse
    assert [(r["child"]["failure"], r["parent"]["failure"]) for r in inverse] == [(True, False), (False, True), (False, True)]
    for name, states in (("correlated", ((F(5, 8), F(1, 2)), (F(1, 2), F(5, 8)))),
                         ("cartesian", product((F(1, 2), F(5, 8)), repeat=2))):
        expected = [dict(source=list(map(str, state)), outputs=[encode((x,), 3, F(1, 16)) for x in state]) for state in states]
        assert control[name] == expected
        simultaneous = any(all(x["failure"] for x in row["outputs"]) for row in expected)
        assert simultaneous == (name == "cartesian")
    for name in ("shared", "cloned"):
        states = [(x, x) for x in VALUES] if name == "shared" else list(product(VALUES, repeat=2))
        expected = []
        for left, right in states:
            a, b = encode((F(1, 2), left)), encode((right, F(64)))
            score = int(a["failure"]) + int(b["failure"])
            expected.append(dict(source=list(map(str, (left, right))), a=a, b=b, fallbacks=score,
                                 difference=str(F(1, 2) + score - 2)))
        section = control["alias"][name]
        assert section == dict(coupling=name, rows=expected, maximum=max(row["fallbacks"] for row in expected))
        assert section["maximum"] == (1 if name == "shared" else 2)
    real = F(1017, 16)
    assert word(0x427e4000, 23) == real and VALUES[1] < real < VALUES[2]
    assert all(word(bits, 7) != real for bits in range(0x427d, 0x4280))
    outputs = [encode((anchor, real, real)) for anchor in (F(1, 2), F(64))]
    assert all(row["failure"] for row in outputs)
    assert control["real"] == dict(value=str(real), fp32_word="427e4000", bf16_admitted=False, fp32_admitted=True, outputs=outputs)


def reject(function):
    try:
        function()
    except (AssertionError, ValueError):
        return
    raise AssertionError("Corrupt evidence accepted")


def require(value):
    assert value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report = load(directory / "report.json")
    assert report["status"] == "passed" and report["revision"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    assert len(report["sources"]) == 8
    for name, digest in report["sources"].items():
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest
    for name, digest in report["table_hashes"].items():
        assert sha256((directory / name).read_bytes()).hexdigest() == digest
    assert all(report[k] is False for k in ("general_proofs_executed", "practical_acquisition", "hardware_energy", "simulator_speedup", "neural_quality"))
    inputs(load(directory / "inputs.json"))
    actual, lookup, flags = actions(load(directory / "actions.json"))
    graph_rows = load(directory / "graphs.json")
    specifications = [(n, mask) for n in range(1, 5) for mask in range(1 << (n * (n - 1) // 2))]
    sources, cuts, nonbipartite = 0, 0, 0
    for row, specification in zip_longest(graph_rows, specifications):
        assert row is not None and specification is not None
        a, b, c = check_graph(row, specification, actual, lookup)
        sources, cuts, nonbipartite = sources + a, cuts + b, nonbipartite + c
    with (directory / "laminar.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    family_count = 0
    for row, family in zip_longest(rows, admissible_families()):
        assert row is not None and family is not None
        check_family(row, family, flags)
        family_count += 1
    control = load(directory / "controls.json")
    check_controls(control)
    bad = copy.deepcopy(graph_rows[-1])
    bad["sources"][0]["fallbacks"] += 1
    reject(lambda: check_graph(bad, specifications[-1], actual, lookup))
    reject(lambda: require(len(graph_rows[:-1]) == len(specifications)))
    index = next(i for i, row in enumerate(rows) if int(row["possible"]))
    bad_family = dict(rows[index], witness="0")
    reject(lambda: check_family(bad_family, int(rows[index]["family"]), flags))
    bad_alias = copy.deepcopy(control)
    bad_alias["alias"]["shared"]["coupling"] = "cloned"
    reject(lambda: check_controls(bad_alias))
    imports = dict(candidate="quantized_resource_topology" in sys.modules, producer="probe_quantized_resource_topology" in sys.modules,
                   old_helpers=any(name in sys.modules for name in ("quantized_observation_fibres", "word_interval_envelopes")),
                   numpy="numpy" in sys.modules, torch="torch" in sys.modules)
    assert not any(imports.values())
    counts = dict(graphs=len(graph_rows), graph_source_rows=sources, cut_rows=cuts, edge_encodings=108,
                  subset_encodings=1215, laminar_families=family_count, laminar_source_rows=81 * family_count,
                  nonbipartite_graphs=nonbipartite)
    assert counts == report["counts"] and (sources, cuts, len(graph_rows)) == (5421, 1098, 75)
    oracle = dict(method="Independent exact integer covering/rounding; every graph/source/cut and every laminar family",
                  counts=counts, numeric_catalogue_sha256=sha256(json.dumps(actual, separators=(",", ":")).encode()).hexdigest(),
                  general_proofs_executed=False)
    (directory / "oracle.json").write_text(json.dumps(oracle, separators=(",", ":")) + "\n")
    audit = dict(status="passed", revision=report["revision"], counts=counts, forbidden_imports=imports,
                 corruptions_rejected=["graph-source-score", "omitted-graph", "laminar-witness", "cloned-provenance"],
                 oracle_sha256=sha256((directory / "oracle.json").read_bytes()).hexdigest())
    (directory / "audit.json").write_text(json.dumps(audit, separators=(",", ":")) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
