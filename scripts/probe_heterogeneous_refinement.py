"""Exact decoded-value experiment for heterogeneous, subset precision changes."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import traceback


CONFIGS = (
    ((4, 5), (3, 3), (0, 0)),
    ((5, 6), (3, 4), (0, 0)),
    ((6, 4), (4, 3), (-1, 1)),
    ((5, 5), (4, 4), (0, 0)),
    ((4, 5, 4), (3, 3, 3), (0, 1, -1)),
    ((5, 4, 4), (3, 3, 3), (1, 0, -1)),
    ((4, 5, 4), (3, 4, 3), (-1, 0, 1)),
    ((5, 5), (4, 3), (0, 0)),
    ((5, 5), (3, 4), (0, 0)),
)
# Stored coefficients are in units of one half, including explicit zero rows.
MATRICES = {
    2: {"Z": [[0, 0], [0, 0]], "I": [[2, 0], [0, 2]],
        "P": [[2, 2]], "M": [[2, -2]], "F": [[2, 2], [0, 1]],
        "Fneg": [[2, -2], [0, 1]], "D": [[2, 2], [2, -2]],
        "C": [[2, 4], [4, 2]]},
    3: {"Z": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        "I": [[2, 0, 0], [0, 2, 0], [0, 0, 2]], "P": [[2, 2, 2]],
        "M": [[2, -2, 2]], "C": [[2, 2, 0], [0, 2, 2]],
        "F": [[2, 2, 2], [0, 1, 0], [0, 0, 1]]},
}
PATHS = ("scripts/probe_heterogeneous_refinement.py",
         "scripts/audit_heterogeneous_refinement.py",
         ".github/workflows/heterogeneous-refinement.yml")


def canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def save(path, value):
    path.write_bytes(canonical(value) + b"\n")


def integer(value):
    value = Fraction(value)
    assert value.denominator == 1
    return value.numerator


def step(exponent, precision):
    return Fraction(2) ** (exponent + 1 - precision)


def reconstruct(value, exponent, precision):
    spacing = step(exponent, precision)
    return round(Fraction(value) / spacing) * spacing


def matvec(matrix, units):
    """Every coefficient participates; no structural receiver shortcut."""
    source = [Fraction(value, 128) for value in units]
    return [integer(256 * sum((Fraction(w, 2) * x for w, x in zip(row, source, strict=True)),
                             Fraction(0))) for row in matrix]


def loss(output, reference):
    return sum((a - b) ** 2 for a, b in zip(output, reference, strict=True))


def prepare_receiver(width, name, matrix):
    gram = [[sum(row[i] * row[j] for row in matrix)
             for j in range(width)] for i in range(width)]
    identity = {"name": name, "width": width, "coefficient_unit": "1/2",
                "version": "heterogeneous-v1", "matrix_sha256": sha256(canonical(matrix)).hexdigest()}
    return {"identity": identity, "matrix_units": matrix, "gram_units": gram,
            "preparation": {"weight_reads": width * len(matrix),
                            "gram_products": width * width * len(matrix),
                            "hash_bytes": len(canonical(matrix))}}


def compile_certificate(config, receiver):
    gram, d, delta = receiver["gram_units"], config["source_steps"], config["fine_steps"]
    width = len(d)
    margins = [2 * d[i] * gram[i][i] - sum(delta[j] * abs(gram[i][j])
               for j in range(width) if i != j) for i in range(width)]
    flags = [all(margins[i] >= 0 for i in range(width) if q[i] < config["p"][i])
             for q in config["actions"]]
    return {"config": config["id"], "domain_sha256": config["domain_sha256"], "receiver": receiver["identity"],
            "contract": "exact_decoded", "margins_twice": margins, "safe": flags,
            "preparation": {"row_tests": width, "diagonal_products": width,
                            "off_diagonal_products": width * (width - 1),
                            "membership_row_reads": sum(sum(a < b for a, b in zip(q, config["p"], strict=True))
                                                        for q in config["actions"]),
                            "receiving_products": 0}}


def observe(config, source):
    for value, base, quantum, bits in zip(source, config["bases"], config["source_steps"],
                                         config["b"], strict=True):
        if not (isinstance(value, int) and base <= value < 2 * base
                and (value - base) % quantum == 0
                and (value - base) // quantum < 2 ** (bits - 1)):
            raise ValueError("source domain not established")
    return {"config": config["id"], "domain_sha256": config["domain_sha256"],
            "source_sha256": sha256(canonical(source)).hexdigest(),
            "word_reads": len(source), "hash_bytes": len(canonical(source))}


def lookup(certificate, observation, expected_receiver, contract="exact_decoded"):
    if contract != "exact_decoded" or certificate["contract"] != contract:
        raise ValueError("native reference needs a separate certificate")
    if (observation["config"] != certificate["config"]
            or observation["domain_sha256"] != certificate["domain_sha256"]
            or certificate["receiver"] != expected_receiver):
        raise ValueError("certificate context changed")
    return certificate["safe"]


def pair_records(path):
    count = 0
    with path.open("wb") as stream:
        for hi, hj, a, b in product((1, 2, 3, 4, 8), (1, 2, 3, 4, 8), range(-4, 5), range(-4, 5)):
            ri, rj = hi - (a % 2), hj - (b % 2)
            candidates = []
            for r, u in product(sorted({-ri, ri}), sorted({-rj, rj})):
                s, v = r + 2 * hi * a, u + 2 * hj * b
                di, dj, c = s * s - r * r, v * v - u * u, s * v - r * u
                assert di >= 0 and dj >= 0
                candidates.append((hj * di + hi * dj - 2 * abs(c), r, u))
            minimum, r, u = min(candidates)
            stream.write(canonical({"hi": hi, "hj": hj, "a": a, "b": b,
                                    "minimum": minimum, "attaining": [r, u]}) + b"\n")
            assert minimum >= 0
            count += 1
    return count


def configuration(index, bits, precisions, exponents):
    config = {"id": f"H{index}", "b": list(bits), "p": list(precisions), "e": list(exponents),
            "bases": [integer(128 * Fraction(2) ** e) for e in exponents],
            "source_steps": [integer(128 * step(e, b)) for b, e in zip(bits, exponents, strict=True)],
            "fine_steps": [integer(128 * step(e, p)) for p, e in zip(precisions, exponents, strict=True)],
            "actions": [list(q) for q in product(*(range(2, p + 1) for p in precisions))]}
    config["domain_sha256"] = sha256(canonical(config)).hexdigest()
    return config


def attaining_source(config, gram, row):
    result = []
    for j, (base, d, delta) in enumerate(zip(config["bases"], config["source_steps"],
                                           config["fine_steps"], strict=True)):
        if j == row:
            result.append(base + delta // 2 + d)
        else:
            sign = (gram[row][j] > 0) - (gram[row][j] < 0)
            result.append(3 * base // 2 - delta // 2 * sign)
    return tuple(result)


def run(directory, protocol):
    configs = [configuration(i, *values) for i, values in enumerate(CONFIGS)]
    receivers = {str(k): {name: prepare_receiver(k, name, matrix) for name, matrix in group.items()}
                 for k, group in MATRICES.items()}
    save(directory / "metadata.json", {"configs": configs, "receivers": receivers,
                                       "source_unit": "1/128", "weight_unit": "1/2",
                                       "output_unit": "1/256", "squared_loss_unit": "1/65536"})
    pair_count = pair_records(directory / "pairs.jsonl")
    certificates, edge_records, witnesses = [], [], []
    source_count = profile_count = row_count = joint_count = 0
    promise_reads = source_hash_bytes = code_reads = lookup_count = 0
    path_nodes = {"P": {}, "F": {}}
    with (directory / "sources.jsonl").open("wb") as source_stream, \
            (directory / "rows.jsonl").open("wb") as row_stream, \
            (directory / "joint.jsonl").open("wb") as joint_stream:
        for config in configs:
            width, cid = len(config["b"]), config["id"]
            group = receivers[str(width)]
            compiled = {name: compile_certificate(config, receiver) for name, receiver in group.items()}
            certificates.extend(compiled.values())
            alphabets = [[base + n * d for n in range(2 ** (b - 1))]
                         for base, d, b in zip(config["bases"], config["source_steps"], config["b"], strict=True)]
            sources = list(product(*alphabets))
            edges = {name: [{"min": None, "max": None, "violations": 0} for _ in config["actions"]]
                     for name in group}
            for sid, source in enumerate(sources):
                observed = observe(config, source)
                promise_reads += observed["word_reads"]
                source_hash_bytes += observed["hash_bytes"]
                codes = [[integer(128 * reconstruct(Fraction(x, 128), e, p))
                          for x, e, p in zip(source, config["e"], q, strict=True)] for q in config["actions"]]
                code_reads += width * len(codes)
                source_stream.write(canonical({"config": cid, "source": sid, "units": source,
                                               "codes": codes, "observation": observed}) + b"\n")
                source_count += 1
                for name, receiver in group.items():
                    # The certificate lookup precedes validation matvecs.
                    assert lookup(compiled[name], observed, receiver["identity"]) == compiled[name]["safe"]
                    lookup_count += 1
                    matrix = receiver["matrix_units"]
                    reference = matvec(matrix, source)
                    outputs = [matvec(matrix, code) for code in codes]
                    losses = [loss(output, reference) for output in outputs]
                    record = {"config": cid, "receiver": name, "source": sid,
                              "reference_units": reference, "outputs_units": outputs, "loss_units": losses}
                    row_stream.write(canonical(record) + b"\n")
                    row_count += 1
                    profile_count += len(codes)
                    for action, (q, coarse_loss) in enumerate(zip(config["actions"], losses, strict=True)):
                        contrast = coarse_loss - losses[-1]
                        stats = edges[name][action]
                        stats["min"] = contrast if stats["min"] is None else min(stats["min"], contrast)
                        stats["max"] = contrast if stats["max"] is None else max(stats["max"], contrast)
                        stats["violations"] += contrast < 0
                        for i in range(width):
                            if q[i] < config["p"][i] and compiled[name]["margins_twice"][i] < 0:
                                witness = attaining_source(config, receiver["gram_units"], i)
                                if source == witness:
                                    hi = config["fine_steps"][i] // (2 * config["source_steps"][i])
                                    predicted = 2 * hi * config["source_steps"][i] * compiled[name]["margins_twice"][i]
                                    assert contrast == predicted < 0
                                    witnesses.append({"kind": "failing_row", "config": cid, "receiver": name,
                                                      "action": action, "row": i, "source": sid,
                                                      "source_units": source, "contrast": contrast})
                        changed = [i for i in range(width) if q[i] < config["p"][i]
                                   and receiver["gram_units"][i][i] > 0]
                        if changed:
                            reverse = list(config["bases"])
                            reverse[changed[0]] += config["fine_steps"][changed[0]]
                            if list(source) == reverse:
                                assert losses[-1] == 0 and contrast > 0
                                witnesses.append({"kind": "reverse", "config": cid, "receiver": name,
                                                  "action": action, "source": sid, "source_units": source,
                                                  "contrast": contrast})
                    if cid == "H3" and name in path_nodes and source in ((144, 176), (176, 144)):
                        path_nodes[name][str(sid)] = record
                    if cid in ("H0", "H3"):
                        for mask in range(1, 2 ** width):
                            menus = []
                            for j in range(width):
                                if mask & (1 << j):
                                    spacing = Fraction(config["fine_steps"][j], 64)
                                    coordinate = Fraction(source[j], 128) / spacing
                                    low = coordinate.numerator // coordinate.denominator
                                    high = -((-coordinate.numerator) // coordinate.denominator)
                                    menus.append(sorted({integer(128 * low * spacing), integer(128 * high * spacing)}))
                                else:
                                    menus.append([codes[-1][j]])
                            flag = all(compiled[name]["margins_twice"][j] >= 0
                                       for j in range(width) if mask & (1 << j))
                            for coarse in product(*menus):
                                output = matvec(matrix, coarse)
                                coarse_loss = loss(output, reference)
                                joint_stream.write(canonical({"config": cid, "receiver": name, "source": sid,
                                                              "mask": mask, "code_units": coarse,
                                                              "output_units": output, "loss_units": coarse_loss,
                                                              "certificate": flag}) + b"\n")
                                assert not flag or losses[-1] <= coarse_loss
                                joint_count += 1
            for name in group:
                for action, stats in enumerate(edges[name]):
                    forward, backward = stats["min"] >= 0, stats["max"] <= 0
                    assert forward == compiled[name]["safe"][action]
                    edge_records.append({"config": cid, "receiver": name, "action": action,
                                         "safe_forward": forward, "safe_reverse": backward, **stats})
    save(directory / "certificates.json", certificates)
    save(directory / "edges.json", edge_records)
    save(directory / "witnesses.json", witnesses)
    graph = {}
    for name in path_nodes:
        def edge(cid, q):
            config = next(c for c in configs if c["id"] == cid)
            action = config["actions"].index(list(q))
            return next(r["safe_forward"] for r in edge_records
                        if r["config"] == cid and r["receiver"] == name and r["action"] == action)
        graph[name] = {"joint": edge("H3", (3, 3)), "first": edge("H7", (3, 3)),
                       "second": edge("H8", (3, 3)), "after_first": edge("H3", (4, 3)),
                       "after_second": edge("H3", (3, 4)), "witness_nodes": path_nodes[name]}
        assert all(graph[name][key] for key in ("joint", "after_first", "after_second"))
        assert not graph[name]["first"] and not graph[name]["second"]
    save(directory / "graph.json", graph)
    config = configs[0]
    source_subset = [x for x in product(*[[base + n * d for n in range(2 ** (b - 1))]
                     for base, d, b in zip(config["bases"], config["source_steps"], config["b"], strict=True)])
                     if all(xi % delta == 0 for xi, delta in zip(x, config["fine_steps"], strict=True))]
    for source in source_subset:
        fine = [integer(128 * reconstruct(Fraction(x, 128), e, p))
                for x, e, p in zip(source, config["e"], config["p"], strict=True)]
        assert fine == list(source)
    rejected = False
    try:
        lookup(certificates[0], {"config": "H0"}, certificates[0]["receiver"], "native_reference")
    except ValueError:
        rejected = True
    assert rejected
    scope = {"tie_parity_removed": {"h": [1, 1], "r": [1, 1], "k": [-1, 0], "gap": -4},
             "coarse_lattice_expanded": {"matrix_units": [[2, 2]], "source_units": [144, 144],
                                         "fine_units": [128, 128], "coarse_units": [32, 256],
                                         "fine_loss_units": 4096, "coarse_loss_units": 0},
             "fine_representable_subdomain": {"config": "H0", "receiver": "P",
                                               "source_units": source_subset, "fine_loss_units": 0},
             "native_query_rejected": rejected}
    save(directory / "scope.json", scope)
    accounting = {"receiver_preparation": [r["preparation"] for group in receivers.values() for r in group.values()],
                  "domain_hash_bytes": sum(len(canonical({k: v for k, v in c.items() if k != "domain_sha256"}))
                                           for c in configs),
                  "certificate_preparation": [c["preparation"] for c in certificates],
                  "cache_serialized_bytes": len(canonical(certificates)),
                  "current_promise_word_reads": promise_reads, "current_promise_hash_bytes": source_hash_bytes,
                  "cached_lookups": lookup_count, "controller_receiving_products": 0,
                  "validation_quantizer_word_reads": code_reads,
                  "validation_profiles": profile_count,
                  "interpretation": "Logical counts only; no native cycles, energy or complete adaptive policy"}
    save(directory / "accounting.json", accounting)
    summary = {"configurations": len(configs), "receivers": sum(map(len, receivers.values())),
               "sources": source_count, "rows": row_count, "profiles": profile_count,
               "joint_choices": joint_count, "pair_records": pair_count, "edges": len(edge_records),
               "witnesses": len(witnesses)}
    assert source_count == 4736 and row_count == 31744 and profile_count == 256000
    assert pair_count == 2025 and len(edge_records) == 464
    save(directory / "producer.json", summary)
    save(directory / "provenance.json", {"protocol_sha256": protocol,
                                          "sources_sha256": {p: sha256(Path(p).read_bytes()).hexdigest() for p in PATHS},
                                          "arithmetic": "Exact decoded Fraction; no native oracle"})
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=False)
    try:
        run(arguments.output, arguments.protocol_sha256)
    except BaseException:
        (arguments.output / "producer-failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
