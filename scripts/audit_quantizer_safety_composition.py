"""Independent exact enumeration of typed atom/product quantizer safety."""

import argparse
from copy import deepcopy
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
import sys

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
LEDGER = dict(extrema=2, cross_level_comparisons=2, boolean_ors=3)
HISTORIES = {}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    return value


@lru_cache(maxsize=1024)
def power(exponent):
    return F(2) ** exponent


def ceiling(number):
    need(number > 0, "positive covering ratio required")
    exponent = number.numerator.bit_length() - number.denominator.bit_length()
    while power(exponent) < number:
        exponent += 1
    while power(exponent - 1) >= number:
        exponent -= 1
    return exponent


def grid_distance(number, exponent):
    step = power(exponent)
    k = number // step
    return min(abs(number - k * step), abs(number - (k + 1) * step))


@lru_cache(maxsize=128)
def failure(number, epsilon):
    if abs(number) <= epsilon:
        HISTORIES[number, epsilon] = dict(value=number, tolerance=epsilon,
                                         first_failure=None, levels=[], reason="magnitude-safe")
        return None
    lower = ceiling(2 * epsilon)
    if power(lower - 1) <= epsilon:
        lower += 1
    upper = ceiling(2 * abs(number))
    levels = []
    for exponent in range(lower, upper + 1):
        distance = grid_distance(number, exponent)
        levels.append(dict(exponent=exponent, distance=distance))
        if distance > epsilon:
            HISTORIES[number, epsilon] = dict(value=number, tolerance=epsilon, first_failure=exponent,
                                             fine_halfstep_bound=power(lower - 2), levels=levels,
                                             coarse_limit=upper, reason="enumerated-first-failure")
            return exponent
    raise ValueError("coarse-grid saturation did not supply a failing level")


def query_type(config):
    positive, negative, epsilon = config
    return dict(positive=positive, negative=negative, tolerance=epsilon)


def identifier(config):
    positive, negative, epsilon = config
    return f"p{positive}/n{negative}/e{epsilon.numerator}-{epsilon.denominator}"


def configurations():
    return [(positive, negative, epsilon) for positive, negative in ((2, 2), (7, 7), (127, 127), (127, 128))
            for epsilon in (F(1, 4), F(3, 8))]


@lru_cache(maxsize=8192)
def point(values, config):
    positive, negative, epsilon = config
    ratio = max((max(F(0), x / positive, -x / negative) for x in values), default=F(0))
    exponent = ceiling(ratio) if ratio else None
    step = power(exponent) if exponent is not None else F(1)
    codes = []
    for x in values:
        low = x // step
        left, right = abs(x - low * step), abs(x - (low + 1) * step)
        code = low if left < right or (left == right and low % 2 == 0) else low + 1
        need(-negative <= code <= positive, "independent code exceeds finite codebook")
        codes.append(code)
    error = max((abs(x - code * step) for x, code in zip(values, codes, strict=True)), default=F(0))
    failures = tuple(failure(x, epsilon) for x in values)
    finite = [x for x in failures if x is not None]
    first = min(finite) if finite else None
    unsafe = error > epsilon
    need(unsafe == (exponent is not None and first is not None and exponent >= first),
         "literal error and first-failure predicate disagree")
    return dict(actual=dict(exponent=exponent, codes=codes, error=error),
                failures=failures, failure=first, unsafe=unsafe)


def direct_summary(states, config):
    records = [point(tuple(values), config) for values in states]
    covers = [r["actual"]["exponent"] for r in records if r["actual"]["exponent"] is not None]
    failures = [r["failure"] for r in records if r["failure"] is not None]
    return dict(query=query_type(config), cover=max(covers) if covers else None,
                failure=min(failures) if failures else None, may_unsafe=any(r["unsafe"] for r in records))


def check_summary(data, expected):
    need(type(data["may_unsafe"]) is bool and all(x is None or type(x) is int
         for x in (data["cover"], data["failure"])), "invalid summary types")
    need(data == encode(expected), "wrong exact safety descriptor")


def preparation(states):
    values = sum(map(len, states))
    return dict(source_states=len(states), source_values_observed=values,
                reference_quantizations=len(states), first_failure_requests=values)


def check_atom(row, config, name):
    need((row["query"], row["atom"]) == (identifier(config), name), "atom binding changed")
    states = FIXTURES[name]
    expected = direct_summary(states, config)
    check_summary(row["summary"], expected)
    need(row["states"] == encode([point(tuple(x), config) for x in states]), "missing/changed atom source state")
    need(row["preparation"] == preparation(states), "atom acquisition ledger changed")
    return expected


def check_product(row, config, names):
    need(row["query"] == identifier(config) and row["atoms"] == list(names)
         and row["coupling"] == "cartesian", "product/type binding changed")
    bindings = list(product(*(range(len(FIXTURES[name])) for name in names)))
    values = [tuple(x for name, state in zip(names, binding, strict=True)
                    for x in FIXTURES[name][state]) for binding in bindings]
    need(len(row["states"]) == len(bindings), "missing product source state")
    for record, binding, source in zip(row["states"], bindings, values, strict=True):
        need(record == encode(dict(indices=binding, **point(source, config))), "product state/code/error mismatch")
    expected = direct_summary(values, config)
    check_summary(row["direct"], expected)
    need(row["direct_reference_work"] == preparation(values), "direct reference ledger changed")
    if len(names) == 2:
        check_summary(row["merged"], expected)
        need(row["merge_ledger"] == LEDGER, "pair merge cost ledger changed")
    else:
        need(len(row["orders"]) == 6, "missing permutation/parenthesization")
        for result, order in zip(row["orders"], permutations(range(3)), strict=True):
            need(result["order"] == list(order), "permutation binding changed")
            check_summary(result["left"], expected)
            check_summary(result["right"], expected)
        need(row["merge_ledger"] == dict(steps=2, per_step=LEDGER), "triple merge ledger changed")
    return expected


def check_controls(data, summaries, pair_results):
    config = (127, 127, F(3, 8))
    key = identifier(config)
    expected_component = {}
    for field, a, b, context in (("cover", "V", "T", "half"), ("failure", "V", "P", "H")):
        expected_component[field] = dict(a=a, b=b, context=context,
                                         before=[summaries[key, a], summaries[key, b]],
                                         after=[pair_results[key, a, context], pair_results[key, b, context]])
        need(expected_component[field]["after"][0]["may_unsafe"]
             and not expected_component[field]["after"][1]["may_unsafe"], "component context did not distinguish atoms")
    expected_component["internal"] = dict(atoms=["locked", "independent"],
                                          summaries=[summaries[key, "locked"], summaries[key, "independent"]])
    need(data["component"] == encode(expected_component), "component necessity context changed")
    locked, independent = summaries[key, "locked"], summaries[key, "independent"]
    need((locked["cover"], locked["failure"], locked["may_unsafe"]) == (0, 0, False)
         and (independent["cover"], independent["failure"], independent["may_unsafe"]) == (0, 0, True),
         "internal-correlation separation failed")
    expected_alias = dict(query=key, locked_source="locked", product_sources=["V", "V"],
                          locked=locked, product=pair_results[key, "V", "V"],
                          naive_independent_result=independent, locked_states=3, product_states=9,
                          independence_inferred=False)
    need(data["alias"] == encode(expected_alias), "locked alias was replaced by independent choices")
    identities, baselines = [], []
    for config in configurations():
        qkey = identifier(config)
        empty = direct_summary([()], config)
        need(empty == summaries[qkey, "zero"], "empty/zero identity failed")
        for name, states in FIXTURES.items():
            summary = summaries[qkey, name]
            identities.append(dict(query=qkey, atom=name, empty=empty, left=summary, right=summary))
            if len(states) == 1:
                predicate = summary["cover"] is not None and summary["failure"] is not None and summary["cover"] >= summary["failure"]
                need(predicate == summary["may_unsafe"], "known-point strong baseline failed")
                baselines.append(dict(query=qkey, atom=name, summary=summary, marginal_predicate=predicate))
    need(data["identities"] == encode(identities) and data["point_baselines"] == encode(baselines),
         "identity/known-point baseline evidence changed")
    rejected = data["type_rejections"]
    changes = (("positive", (7, 127, F(3, 8))), ("negative", (127, 128, F(3, 8))), ("tolerance", (127, 127, F(1, 4))))
    need(len(rejected) == 3, "missing query type rejection")
    for row, (changed, other) in zip(rejected, changes, strict=True):
        need(row == encode(dict(changed=changed, left=query_type((127, 127, F(3, 8))), right=query_type(other),
                                 rejected=True, error_type="ValueError", error="query types must agree before merging")),
             "query type rejection evidence changed")


def rejected(callback, label):
    try:
        callback()
    except ValueError:
        return label
    raise ValueError("corruption was accepted: " + label)


def audit(directory):
    report = json.loads((directory / "report.json").read_text())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    need(report["status"] == "complete" and report["revision"] == revision and report["python"] == "3.12.16", "producer source/version incomplete")
    need(report["sources"] == {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in FILES}, "source hashes mismatch")
    need(set(report["files"]) == {"atoms.json", "pairs.json", "triples.json", "controls.json"}, "producer inventory changed")
    for name, metadata in report["files"].items():
        raw = (directory / name).read_bytes()
        need(metadata == dict(bytes=len(raw), sha256=sha256(raw).hexdigest()), "table hash mismatch")
    need(report["claims"] == dict(novelty=False, general_theorem_executed=False, hardware_energy=False,
                                  hardware_cycles=False, neural_quality=False, free_atom_acquisition=False), "scope changed")
    atoms, pairs, triples, controls = [json.loads((directory / name).read_text()) for name in
                                       ("atoms.json", "pairs.json", "triples.json", "controls.json")]
    need(atoms["fixtures"] == encode(FIXTURES), "base source relation/fixture inventory changed")
    need(atoms["queries"] == encode([dict(id=identifier(c), type=query_type(c)) for c in configurations()]), "query domain changed")
    need(len(atoms["rows"]) == 72 and len(pairs) == 648 and len(triples) == 72, "missing prescribed cases")
    summaries, pair_results = {}, {}
    base_checks, pair_checks, triple_checks = [], [], []
    for row, (config, name) in zip(atoms["rows"], ((c, n) for c in configurations() for n in FIXTURES), strict=True):
        result = check_atom(row, config, name)
        summaries[identifier(config), name] = result
        base_checks.append(dict(query=identifier(config), atom=name, direct=result))
    for row, (config, left, right) in zip(pairs, ((c, a, b) for c in configurations() for a, b in product(FIXTURES, repeat=2)), strict=True):
        result = check_product(row, config, (left, right))
        pair_results[identifier(config), left, right] = result
        pair_checks.append(dict(query=identifier(config), atoms=(left, right), direct=result, states=len(row["states"])))
    for row, (config, names) in zip(triples, ((c, n) for c in configurations() for n in TRIPLES), strict=True):
        result = check_product(row, config, names)
        triple_checks.append(dict(query=identifier(config), atoms=names, direct=result, states=len(row["states"]), verified_merge_results=12))
    check_controls(controls, summaries, pair_results)
    counts = dict(base_atoms=72, base_states=sum(len(r["states"]) for r in atoms["rows"]), pair_cases=648,
                  pair_states=sum(len(r["states"]) for r in pairs), triple_cases=72, triple_states=sum(len(r["states"]) for r in triples),
                  triple_merge_results=864, identity_cases=72, point_baselines=40, type_rejections=3)
    need(report["counts"] == counts and (counts["base_states"], counts["pair_states"], counts["triple_states"]) == (184, 4232, 712), "coverage counts changed")
    wrong_atom = deepcopy(atoms["rows"][0]); wrong_atom["summary"]["cover"] += 1
    missing_state = deepcopy(pairs[0]); missing_state["states"].pop()
    wrong_alias = deepcopy(controls); wrong_alias["alias"]["locked"] = wrong_alias["alias"]["product"]
    wrong_context = deepcopy(controls); wrong_context["component"]["cover"]["after"][0]["may_unsafe"] = False
    rejections = [rejected(lambda: check_atom(wrong_atom, configurations()[0], "V"), "changed-cover-level"),
                  rejected(lambda: check_product(missing_state, configurations()[0], ("V", "V")), "missing-product-state"),
                  rejected(lambda: check_controls(wrong_alias, summaries, pair_results), "aliased-source-relation"),
                  rejected(lambda: check_controls(wrong_context, summaries, pair_results), "context-safety-result")]
    forbidden = {name: name in sys.modules for name in ("quantizer_safety_composition", "probe_quantizer_safety_composition",
                  "adaptive_adverse_sources", "audit_finite_source_composition", "audit_common_adverse_sources")}
    need(not any(forbidden.values()), "auditor imported candidate/old helper/oracle")
    histories = [value for _, value in sorted(HISTORIES.items())]
    evidence = dict(scalar_histories=histories, atoms=base_checks, pairs=pair_checks, triples=triple_checks,
                    controls_checked=True, corruptions_rejected=rejections)
    (directory / "oracle.json").write_text(json.dumps(encode(evidence), separators=(",", ":")) + "\n")
    return dict(status="complete", revision=revision, counts=counts, corruptions_rejected=rejections,
                forbidden_imports=forbidden, scalar_histories=len(histories),
                scalar_grid_evaluations=sum(len(r["levels"]) for r in histories),
                oracle_sha256=sha256((directory / "oracle.json").read_bytes()).hexdigest(),
                general_theorem_executed=False, novelty_claim=False, hardware_claim=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory.resolve()
    directory.relative_to(ROOT / "results")
    result = dict(status="running")
    try:
        result = audit(directory)
    except Exception as error:
        result.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
