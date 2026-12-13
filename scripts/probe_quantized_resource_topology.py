"""Preserve complete finite numerical actions, graph claims and laminar families."""

import argparse
import csv
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import platform
import subprocess

from quantized_resource_topology import (
    LEVELS, bipartite, comparison_upper, cut, decision, graph_edges, laminar,
    minimal_uncertain, splice,
)
from word_interval_envelopes import SourceFormat

ROOT = Path(__file__).resolve().parents[1]
FILES = ("scripts/quantized_resource_topology.py", "scripts/probe_quantized_resource_topology.py",
         "scripts/audit_quantized_resource_topology.py", "tests/test_quantized_resource_topology.py",
         ".github/workflows/quantized-resource-topology.yml", "scripts/quantized_observation_fibres.py",
         "scripts/word_interval_envelopes.py", "scripts/research_log_capsule.py")
STATES = tuple(product(range(3), repeat=4))
SCOPES = tuple(tuple(i for i in range(4) if mask >> i & 1) for mask in range(1, 16))


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def catalogue():
    edges = []
    lookup = {}
    for pair in combinations(range(4), 2):
        for left, right in product(range(3), repeat=2):
            for kind, anchor in enumerate((F(1, 2), F(64))):
                row = decision((anchor, LEVELS[left], LEVELS[right]))
                assert row["failure"] == ((2 if kind == 0 else 1) in (left, right))
                lookup[pair, left, right, kind] = len(edges)
                edges.append(dict(pair=list(pair), digits=[left, right], kind=kind, encoding=row))
    subsets = [[decision(tuple(LEVELS[state[i]] for i in scope)) for scope in SCOPES] for state in STATES]
    flags = [sum(int(row["failure"]) << i for i, row in enumerate(rows)) for rows in subsets]
    assert len(edges) == 108 and sum(map(len, subsets)) == 1215
    return dict(edges=edges, subsets=subsets), lookup, flags


def graphs(actions, lookup):
    result = []
    for n in range(1, 5):
        for mask in range(1 << (n * (n - 1) // 2)):
            edges = graph_edges(n, mask)
            cuts = [[list(bits), cut(edges, bits)] for bits in product(range(2), repeat=n)]
            maximum_cut = max(row[1] for row in cuts)
            rows = []
            for state in product(range(3), repeat=n):
                refs = [lookup[pair, state[pair[0]], state[pair[1]], kind] for pair in edges for kind in (0, 1)]
                flags = [actions["edges"][i]["encoding"]["failure"] for i in refs]
                failure_mask = sum(int(flag) << i for i, flag in enumerate(flags))
                score = sum(flags)
                labels = tuple(int(digit == 2) for digit in state)
                upper = len(edges) + cut(edges, labels)
                assert score <= upper and (0 in state or score == upper)
                difference = F(1, 2) + score - 2 * len(edges)
                rows.append(dict(digits=list(state), action_refs=refs, failure_mask=failure_mask,
                                 fallbacks=score, labels=list(labels), normalized_upper=upper, difference=str(difference)))
            maximum = max(row["fallbacks"] for row in rows)
            assert maximum == len(edges) + maximum_cut
            is_bipartite = bipartite(n, edges)
            assert is_bipartite == (maximum == 2 * len(edges))
            if edges:
                assert 3 * (2 * len(edges)) <= 4 * maximum
            bound = comparison_upper(n, edges, F(1, 2), 1)
            assert max(F(row["difference"]) for row in rows) <= bound
            result.append(dict(n=n, mask=mask, edges=list(edges), sources=rows, cuts=cuts,
                               maximum=maximum, maximum_cut=maximum_cut, bipartite=is_bipartite,
                               comparison_upper=str(bound), real_fallbacks=2 * len(edges)))
    assert len(result) == 75 and sum(len(g["sources"]) for g in result) == 5421
    assert sum(len(g["cuts"]) for g in result) == 1098
    return result


def families(path, flags):
    possible = 0
    for mask in flags:
        possible |= mask
    count = 0
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("family", "possible", "minimal", "witness", "maximum", "cost_hex"))
        for family in range(1 << 15):
            indices = [i for i in range(15) if family >> i & 1]
            scopes = tuple(SCOPES[i] for i in indices)
            if not laminar(scopes):
                continue
            local_possible = sum(int(bool(possible >> index & 1)) << j for j, index in enumerate(indices))
            minimal = minimal_uncertain(scopes, local_possible)
            witnesses = {}
            for j in minimal:
                source_index = next(i for i, source_flags in enumerate(flags) if source_flags >> indices[j] & 1)
                witnesses[j] = tuple(LEVELS[STATES[source_index][coordinate]] for coordinate in scopes[j])
            source = splice(scopes, local_possible, witnesses, (LEVELS[0],) * 4)
            identifier = STATES.index(tuple(LEVELS.index(value) for value in source))
            expected = possible & family
            assert flags[identifier] & family == expected
            costs = [(mask & family).bit_count() for mask in flags]
            assert max(costs) == expected.bit_count()
            minimal_mask = sum(1 << indices[j] for j in minimal)
            writer.writerow((family, expected, minimal_mask, identifier, max(costs), "".join(format(value, "x") for value in costs)))
            count += 1
    return count


def controls():
    inverse = [dict(z=str(z), child=decision((z,), 63, F(3, 4)),
                    parent=decision((F(1), z), 127, F(3, 4))) for z in (F(127), F(255, 2), F(128))]
    correlated = [dict(source=list(map(str, state)), outputs=[decision((x,), 3, F(1, 16)) for x in state])
                  for state in ((F(5, 8), F(1, 2)), (F(1, 2), F(5, 8)))]
    cartesian = [dict(source=list(map(str, state)), outputs=[decision((x,), 3, F(1, 16)) for x in state])
                 for state in product((F(1, 2), F(5, 8)), repeat=2)]
    alias = {}
    for name in ("shared", "cloned"):
        source = [(z, z) for z in LEVELS] if name == "shared" else list(product(LEVELS, repeat=2))
        rows = []
        for left, right in source:
            a, b = decision((F(1, 2), left)), decision((right, F(64)))
            score = int(a["failure"]) + int(b["failure"])
            rows.append(dict(source=list(map(str, (left, right))), a=a, b=b, fallbacks=score,
                             difference=str(F(1, 2) + score - 2)))
        alias[name] = dict(coupling=name, rows=rows, maximum=max(row["fallbacks"] for row in rows))
    assert alias["shared"]["maximum"] == 1 and alias["cloned"]["maximum"] == 2
    real = F(1017, 16)
    real_rows = [decision((anchor, real, real)) for anchor in (F(1, 2), F(64))]
    assert all(row["failure"] for row in real_rows)
    assert not SourceFormat(8, -126, 127).contains(real) and SourceFormat(24, -126, 127).contains(real)
    return dict(inversion=inverse, correlated=correlated, cartesian=cartesian, alias=alias,
                real=dict(value=str(real), fp32_word="427e4000", bf16_admitted=False, fp32_admitted=True, outputs=real_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    report = dict(status="started", revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  python=platform.python_version(), sources={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  general_proofs_executed=False, practical_acquisition=False, hardware_energy=False,
                  simulator_speedup=False, neural_quality=False)
    save(output / "report.json", report)
    try:
        save(output / "inputs.json", dict(levels=list(map(str, LEVELS)), bf16_words=["427d", "427e", "427f"],
                                          bracket_words=["427c", "4280"], states=[list(s) for s in STATES],
                                          scopes=[list(s) for s in SCOPES], q=127, tolerance="3/8",
                                          cost=dict(low=1, increment=1, overhead="1/2"), family_candidates=32768))
        actions, lookup, flags = catalogue()
        save(output / "actions.json", actions)
        graph_rows = graphs(actions, lookup)
        save(output / "graphs.json", graph_rows)
        family_count = families(output / "laminar.csv", flags)
        save(output / "controls.json", controls())
        report.update(status="passed", counts=dict(graphs=75, graph_source_rows=5421, cut_rows=1098,
                      edge_encodings=108, subset_encodings=1215, laminar_families=family_count,
                      laminar_source_rows=81 * family_count, nonbipartite_graphs=sum(not g["bipartite"] for g in graph_rows)),
                      table_hashes={name: sha256((output / name).read_bytes()).hexdigest()
                                    for name in ("inputs.json", "actions.json", "graphs.json", "laminar.csv", "controls.json")})
    except Exception as error:
        report.update(status="failed", failure=repr(error))
        raise
    finally:
        save(output / "report.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
