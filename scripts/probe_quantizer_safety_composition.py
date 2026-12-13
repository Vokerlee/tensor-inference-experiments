"""Preserve complete finite atoms, Cartesian products and typed safety merges."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import platform
import subprocess

from quantizer_safety_composition import MERGE_LEDGER, Query, Summary, merge_independent, observe

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "scripts/quantizer_safety_composition.py", "scripts/probe_quantizer_safety_composition.py",
    "scripts/audit_quantizer_safety_composition.py", "tests/test_quantizer_safety_composition.py",
    ".github/workflows/quantizer-safety-composition.yml", "scripts/adaptive_adverse_sources.py",
    "scripts/research_log_capsule.py",
)
J = (F(253, 4), F(127, 2), F(255, 4))
FIXTURES = dict(V=[(z,) for z in J], T=[(F(127, 2),)], P=[(F(255, 4),)],
                half=[(F(1, 2),)], H=[(F(64),)], zero=[(F(0),)],
                locked=[(z, z) for z in J], independent=list(product(J, repeat=2)),
                signed=[(-z,) for z in J])
TRIPLES = (("V", "V", "V"), ("locked", "V", "zero"), ("independent", "half", "H"),
           ("signed", "T", "V"), ("zero", "V", "zero"), ("half", "H", "P"),
           ("independent", "locked", "T"), ("T", "P", "H"), ("V", "H", "half"))


def encode(value):
    if isinstance(value, (Summary, Query)):
        return encode(value.as_dict())
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    return value


def queries():
    return [Query(positive, negative, epsilon)
            for positive, negative in ((2, 2), (7, 7), (127, 127), (127, 128))
            for epsilon in (F(1, 4), F(3, 8))]


def identifier(query):
    epsilon = query.tolerance
    return f"p{query.positive}/n{query.negative}/e{epsilon.numerator}-{epsilon.denominator}"


def reference_product(names, query):
    indices = list(product(*(range(len(FIXTURES[name])) for name in names)))
    values = [tuple(x for name, state in zip(names, binding, strict=True)
                    for x in FIXTURES[name][state]) for binding in indices]
    result = observe(values, query)
    return dict(direct=result["summary"], direct_reference_work=result["preparation"],
                states=[dict(indices=binding, **record) for binding, record in zip(indices, result["states"], strict=True)])


def tables():
    atoms, pairs, triples = [], [], []
    summaries = {}
    pair_lookup = {}
    for query in queries():
        key = identifier(query)
        for name, states in FIXTURES.items():
            observed = observe(states, query)
            summaries[key, name] = observed["summary"]
            atoms.append(dict(query=key, atom=name, summary=observed["summary"],
                              preparation=observed["preparation"], states=observed["states"]))
        for left, right in product(FIXTURES, repeat=2):
            merged = merge_independent(summaries[key, left], summaries[key, right])
            direct = reference_product((left, right), query)
            if merged != direct["direct"]:
                raise ValueError("pair composition failed")
            row = dict(query=key, atoms=(left, right), coupling="cartesian", merged=merged,
                       merge_ledger=MERGE_LEDGER, **direct)
            pairs.append(row)
            pair_lookup[key, left, right] = row
        for names in TRIPLES:
            direct = reference_product(names, query)
            orders = []
            for order in permutations(range(3)):
                a, b, c = [summaries[key, names[i]] for i in order]
                left = merge_independent(merge_independent(a, b), c)
                right = merge_independent(a, merge_independent(b, c))
                if left != right or left != direct["direct"]:
                    raise ValueError("triple composition failed")
                orders.append(dict(order=order, left=left, right=right))
            triples.append(dict(query=key, atoms=names, coupling="cartesian", orders=orders,
                                merge_ledger=dict(steps=2, per_step=MERGE_LEDGER), **direct))
    return dict(fixtures=FIXTURES, queries=[dict(id=identifier(q), type=q) for q in queries()], rows=atoms), pairs, triples, summaries, pair_lookup


def controls(summaries, pair_lookup):
    query = Query(127, 127, F(3, 8))
    key = identifier(query)
    component = {}
    for field, a, b, context in (("cover", "V", "T", "half"), ("failure", "V", "P", "H")):
        component[field] = dict(a=a, b=b, context=context,
                                before=[summaries[key, a], summaries[key, b]],
                                after=[pair_lookup[key, a, context]["direct"], pair_lookup[key, b, context]["direct"]])
    component["internal"] = dict(atoms=["locked", "independent"],
                                  summaries=[summaries[key, "locked"], summaries[key, "independent"]])
    alias = dict(query=key, locked_source="locked", product_sources=["V", "V"],
                 locked=summaries[key, "locked"], product=pair_lookup[key, "V", "V"]["direct"],
                 naive_independent_result=merge_independent(summaries[key, "V"], summaries[key, "V"]),
                 locked_states=len(FIXTURES["locked"]), product_states=len(FIXTURES["independent"]),
                 independence_inferred=False)
    identities, points = [], []
    for q in queries():
        qkey = identifier(q)
        empty = observe([()], q)["summary"]
        for name, states in FIXTURES.items():
            summary = summaries[qkey, name]
            identities.append(dict(query=qkey, atom=name, empty=empty,
                                   left=merge_independent(empty, summary), right=merge_independent(summary, empty)))
            if len(states) == 1:
                points.append(dict(query=qkey, atom=name, summary=summary,
                                   marginal_predicate=summary.cover is not None and summary.failure is not None
                                   and summary.cover >= summary.failure))
    rejections = []
    for changed, other in (("positive", Query(7, 127, F(3, 8))),
                           ("negative", Query(127, 128, F(3, 8))),
                           ("tolerance", Query(127, 127, F(1, 4)))):
        try:
            merge_independent(summaries[key, "V"], observe([(0,)], other)["summary"])
        except ValueError as error:
            rejections.append(dict(changed=changed, left=query, right=other,
                                   rejected=True, error_type=type(error).__name__, error=str(error)))
        else:
            raise ValueError("incompatible query types were accepted")
    return dict(component=component, alias=alias, identities=identities,
                point_baselines=points, type_rejections=rejections)


def run(output):
    output = output.resolve()
    output.relative_to(ROOT / "results")
    if subprocess.check_output(["git", "-c", "index.threads=1", "-c", "core.preloadIndex=false", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("commit the frozen sources before execution")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", python=platform.python_version(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  sources={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  claims=dict(novelty=False, general_theorem_executed=False, hardware_energy=False,
                              hardware_cycles=False, neural_quality=False, free_atom_acquisition=False))
    try:
        atoms, pairs, triples, summaries, pair_lookup = tables()
        control = controls(summaries, pair_lookup)
        for name, value in {"atoms.json": atoms, "pairs.json": pairs, "triples.json": triples, "controls.json": control}.items():
            (output / name).write_text(json.dumps(encode(value), separators=(",", ":")) + "\n")
        report.update(status="complete", counts=dict(base_atoms=len(atoms["rows"]),
                      base_states=sum(len(row["states"]) for row in atoms["rows"]),
                      pair_cases=len(pairs), pair_states=sum(len(row["states"]) for row in pairs),
                      triple_cases=len(triples), triple_states=sum(len(row["states"]) for row in triples),
                      triple_merge_results=sum(2 * len(row["orders"]) for row in triples),
                      identity_cases=len(control["identities"]), point_baselines=len(control["point_baselines"]), type_rejections=3))
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["files"] = {p.name: dict(bytes=p.stat().st_size, sha256=sha256(p.read_bytes()).hexdigest())
                           for p in sorted(output.glob("*.json")) if p.name != "report.json"}
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
