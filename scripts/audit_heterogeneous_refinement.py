"""Independent integer audit of the frozen heterogeneous-refinement corpus."""

import argparse
import copy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import traceback


SPECS = (
    ((4, 5), (3, 3), (0, 0)), ((5, 6), (3, 4), (0, 0)),
    ((6, 4), (4, 3), (-1, 1)), ((5, 5), (4, 4), (0, 0)),
    ((4, 5, 4), (3, 3, 3), (0, 1, -1)),
    ((5, 4, 4), (3, 3, 3), (1, 0, -1)),
    ((4, 5, 4), (3, 4, 3), (-1, 0, 1)),
    ((5, 5), (4, 3), (0, 0)), ((5, 5), (3, 4), (0, 0)),
)
COEFFICIENTS = {
    "2": {"Z": [[0, 0], [0, 0]], "I": [[2, 0], [0, 2]], "P": [[2, 2]],
          "M": [[2, -2]], "F": [[2, 2], [0, 1]], "Fneg": [[2, -2], [0, 1]],
          "D": [[2, 2], [2, -2]], "C": [[2, 4], [4, 2]]},
    "3": {"Z": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
          "I": [[2, 0, 0], [0, 2, 0], [0, 0, 2]], "P": [[2, 2, 2]],
          "M": [[2, -2, 2]], "C": [[2, 2, 0], [0, 2, 2]],
          "F": [[2, 2, 2], [0, 1, 0], [0, 0, 1]]},
}
SOURCE_PATHS = ("scripts/probe_heterogeneous_refinement.py", "scripts/audit_heterogeneous_refinement.py",
                ".github/workflows/heterogeneous-refinement.yml")


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def write(path, value):
    path.write_bytes(encoded(value) + b"\n")


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def finish(iterator):
    assert next(iterator, None) is None, "unexpected extra semantic unit"


def expected_config(index, bits, fine, exponents):
    result = {"id": "H" + str(index), "b": list(bits), "p": list(fine), "e": list(exponents),
              "bases": [1 << (7 + e) for e in exponents],
              "source_steps": [1 << (8 + e - b) for b, e in zip(bits, exponents, strict=True)],
              "fine_steps": [1 << (8 + e - p) for p, e in zip(fine, exponents, strict=True)],
              "actions": list(map(list, product(*(range(2, p + 1) for p in fine))))}
    result["domain_sha256"] = sha256(encoded(result)).hexdigest()
    return result


def independent_gram(matrix):
    columns = list(zip(*matrix, strict=True))
    return [[sum(a * b for a, b in zip(left, right, strict=True))
             for right in columns] for left in columns]


def check_metadata(metadata):
    configs = [expected_config(i, *spec) for i, spec in enumerate(SPECS)]
    assert metadata["configs"] == configs
    assert (metadata["source_unit"], metadata["weight_unit"], metadata["output_unit"],
            metadata["squared_loss_unit"]) == ("1/128", "1/2", "1/256", "1/65536")
    assert set(metadata["receivers"]) == set(COEFFICIENTS)
    for width, matrices in COEFFICIENTS.items():
        assert set(metadata["receivers"][width]) == set(matrices)
        for name, matrix in matrices.items():
            receiver = metadata["receivers"][width][name]
            assert receiver["matrix_units"] == matrix
            assert receiver["gram_units"] == independent_gram(matrix)
            assert receiver["identity"] == {"name": name, "width": int(width), "coefficient_unit": "1/2",
                                            "version": "heterogeneous-v1",
                                            "matrix_sha256": sha256(encoded(matrix)).hexdigest()}
            assert receiver["preparation"] == {"weight_reads": int(width) * len(matrix),
                                               "gram_products": int(width) ** 2 * len(matrix),
                                               "hash_bytes": len(encoded(matrix))}
    return configs


def rne_units(value, spacing):
    quotient, remainder = divmod(value, spacing)
    return (quotient + int(2 * remainder > spacing or
                           (2 * remainder == spacing and quotient % 2))) * spacing


def source_grid(config):
    return list(product(*[range(base, 2 * base, quantum)
                          for base, quantum in zip(config["bases"], config["source_steps"], strict=True)]))


def check_source(record, config, sid, vector):
    assert record["config"] == config["id"] and record["source"] == sid
    assert record["units"] == list(vector)
    codes = [[rne_units(x, 1 << (8 + e - p)) for x, e, p in zip(vector, config["e"], q, strict=True)]
             for q in config["actions"]]
    assert record["codes"] == codes
    assert record["observation"] == {"config": config["id"], "domain_sha256": config["domain_sha256"],
                                      "source_sha256": sha256(encoded(vector)).hexdigest(),
                                      "word_reads": len(vector), "hash_bytes": len(encoded(vector))}
    return codes


def expected_certificate(config, receiver):
    size = len(config["b"])
    matrix = independent_gram(receiver["matrix_units"])
    margins = []
    for i, row in enumerate(matrix):
        left = 2 * config["source_steps"][i] * row[i]
        right = sum(abs(entry) * config["fine_steps"][j] for j, entry in enumerate(row) if i != j)
        margins.append(left - right)
    safe = [all(margins[i] >= 0 for i, precision in enumerate(q) if precision != config["p"][i])
            for q in config["actions"]]
    return {"config": config["id"], "domain_sha256": config["domain_sha256"], "receiver": receiver["identity"],
            "contract": "exact_decoded", "margins_twice": margins, "safe": safe,
            "preparation": {"row_tests": size, "diagonal_products": size,
                            "off_diagonal_products": size * (size - 1),
                            "membership_row_reads": sum(sum(a != b for a, b in zip(q, config["p"], strict=True))
                                                        for q in config["actions"]), "receiving_products": 0}}


def direct(matrix, vector):
    output = [0 for _ in matrix]
    for column, value in enumerate(vector):
        for row, weights in enumerate(matrix):
            output[row] += weights[column] * value
    return output


def squared(left, right):
    return sum((a - b) * (a - b) for a, b in zip(left, right, strict=True))


def check_row(record, config, receiver, sid, source, codes):
    reference = direct(receiver["matrix_units"], source)
    outputs = [direct(receiver["matrix_units"], code) for code in codes]
    losses = [squared(vector, reference) for vector in outputs]
    expected = {"config": config["id"], "receiver": receiver["identity"]["name"], "source": sid,
                "reference_units": reference, "outputs_units": outputs, "loss_units": losses}
    assert record == expected
    return losses


def check_pairs(path):
    rows = iter(records(path))
    combinations = residuals = 0
    for hi, hj, a, b in product((1, 2, 3, 4, 8), (1, 2, 3, 4, 8), range(-4, 5), range(-4, 5)):
        row = next(rows)
        assert [row[k] for k in ("hi", "hj", "a", "b")] == [hi, hj, a, b]
        bound_i, bound_j = hi - (a & 1), hj - (b & 1)
        minima = []
        for ri in range(-bound_i, bound_i + 1):
            for rj in range(-bound_j, bound_j + 1):
                si, sj = ri + 2 * hi * a, rj + 2 * hj * b
                di, dj, cross = si ** 2 - ri ** 2, sj ** 2 - rj ** 2, si * sj - ri * rj
                gap = hj * di + hi * dj - 2 * abs(cross)
                assert min(di, dj, gap) >= 0
                if b == 0:
                    assert hj * di >= 2 * abs(cross)
                minima.append(gap)
                residuals += 1
        assert min(minima) == row["minimum"]
        ri, rj = row["attaining"]
        assert abs(ri) == bound_i and abs(rj) == bound_j
        si, sj = ri + 2 * hi * a, rj + 2 * hj * b
        assert hj * (si ** 2 - ri ** 2) + hi * (sj ** 2 - rj ** 2) - 2 * abs(si * sj - ri * rj) == row["minimum"]
        combinations += 1
    finish(rows)
    return combinations, residuals


def check_witness(witness, configs, receivers, sources, output_rows):
    config = configs[int(witness["config"][1:])]
    receiver = receivers[str(len(config["b"]))][witness["receiver"]]
    q = config["actions"][witness["action"]]
    gram = independent_gram(receiver["matrix_units"])
    certificate = expected_certificate(config, receiver)
    if witness["kind"] == "failing_row":
        row = witness["row"]
        assert q[row] < config["p"][row] and certificate["margins_twice"][row] < 0
        expected = [base + delta // 2 + d if j == row else
                    3 * base // 2 - (delta // 2) * ((gram[row][j] > 0) - (gram[row][j] < 0))
                    for j, (base, d, delta) in enumerate(zip(config["bases"], config["source_steps"],
                                                            config["fine_steps"], strict=True))]
        hi = config["fine_steps"][row] // (2 * config["source_steps"][row])
        assert witness["contrast"] == 2 * hi * config["source_steps"][row] * certificate["margins_twice"][row] < 0
    else:
        assert witness["kind"] == "reverse"
        live = [i for i in range(len(q)) if q[i] < config["p"][i] and gram[i][i] > 0]
        assert live
        expected = list(config["bases"])
        expected[live[0]] += config["fine_steps"][live[0]]
        assert witness["contrast"] > 0
    assert witness["source_units"] == expected
    assert sources[(config["id"], witness["source"])]["units"] == expected
    losses = output_rows[(config["id"], witness["receiver"], witness["source"])]["loss_units"]
    assert witness["contrast"] == losses[witness["action"]] - losses[-1]
    if witness["kind"] == "reverse":
        assert losses[-1] == 0


def run(directory, protocol):
    metadata = read(directory / "metadata.json")
    configs = check_metadata(metadata)
    receivers = metadata["receivers"]
    expected_certs = [expected_certificate(config, receiver) for config in configs
                      for receiver in receivers[str(len(config["b"]))].values()]
    certificates = read(directory / "certificates.json")
    # JSON maps are canonicalized in the producer, so certificate order is not a premise.
    key = lambda item: (item["config"], item["receiver"]["name"])
    assert sorted(certificates, key=key) == sorted(expected_certs, key=key)
    certificate_index = {key(c): c for c in expected_certs}
    source_iterator, row_iterator = iter(records(directory / "sources.jsonl")), iter(records(directory / "rows.jsonl"))
    sources, output_rows, edges = {}, {}, {}
    profile_count = promise_reads = promise_hash_bytes = code_reads = lookup_count = 0
    for config in configs:
        cid, width = config["id"], len(config["b"])
        for name in receivers[str(width)]:
            for action in range(len(config["actions"])):
                edges[(cid, name, action)] = {"min": None, "max": None, "violations": 0}
        for sid, source in enumerate(source_grid(config)):
            source_record = next(source_iterator)
            codes = check_source(source_record, config, sid, source)
            sources[(cid, sid)] = source_record
            promise_reads += width
            promise_hash_bytes += len(encoded(source))
            code_reads += width * len(codes)
            for name in COEFFICIENTS[str(width)]:
                receiver = receivers[str(width)][name]
                record = next(row_iterator)
                losses = check_row(record, config, receiver, sid, source, codes)
                output_rows[(cid, name, sid)] = record
                profile_count += len(losses)
                lookup_count += 1
                for action, error in enumerate(losses):
                    gap = error - losses[-1]
                    stats = edges[(cid, name, action)]
                    stats["min"] = gap if stats["min"] is None else min(stats["min"], gap)
                    stats["max"] = gap if stats["max"] is None else max(stats["max"], gap)
                    stats["violations"] += gap < 0
    finish(source_iterator)
    finish(row_iterator)
    expected_edges = []
    for (cid, name, action), stats in edges.items():
        assert (stats["min"] >= 0) == certificate_index[(cid, name)]["safe"][action]
        expected_edges.append({"config": cid, "receiver": name, "action": action,
                               "safe_forward": stats["min"] >= 0, "safe_reverse": stats["max"] <= 0, **stats})
    edge_key = lambda record: (record["config"], record["receiver"], record["action"])
    assert sorted(read(directory / "edges.json"), key=edge_key) == sorted(expected_edges, key=edge_key)
    witnesses = read(directory / "witnesses.json")
    expected_witnesses = set()
    for config in configs:
        for name, receiver in receivers[str(len(config["b"]))].items():
            gram = independent_gram(receiver["matrix_units"])
            margins = certificate_index[(config["id"], name)]["margins_twice"]
            for action, q in enumerate(config["actions"]):
                changed = [i for i, value in enumerate(q) if value < config["p"][i]]
                for i in changed:
                    if margins[i] < 0:
                        expected_witnesses.add((config["id"], name, action, "failing_row", i))
                if any(gram[i][i] for i in changed):
                    expected_witnesses.add((config["id"], name, action, "reverse", None))
    seen = set()
    for witness in witnesses:
        check_witness(witness, configs, receivers, sources, output_rows)
        unit = (witness["config"], witness["receiver"], witness["action"], witness["kind"], witness.get("row"))
        assert unit not in seen
        seen.add(unit)
    assert seen == expected_witnesses
    pair_count, residual_count = check_pairs(directory / "pairs.jsonl")
    joint_iterator = iter(records(directory / "joint.jsonl"))
    joint_count = 0
    for config in (configs[0], configs[3]):
        cid = config["id"]
        for sid, source in enumerate(source_grid(config)):
            for name in COEFFICIENTS["2"]:
                receiver = receivers["2"][name]
                reference = direct(receiver["matrix_units"], source)
                fine_loss = output_rows[(cid, name, sid)]["loss_units"][-1]
                for mask in range(1, 4):
                    menus = []
                    for j in range(2):
                        if mask & (1 << j):
                            step = config["fine_steps"][j] * 2
                            low, rem = divmod(source[j], step)
                            menus.append([low * step] if rem == 0 else [low * step, (low + 1) * step])
                        else:
                            menus.append([sources[(cid, sid)]["codes"][-1][j]])
                    flag = all(certificate_index[(cid, name)]["margins_twice"][j] >= 0
                               for j in range(2) if mask & (1 << j))
                    for coarse in product(*menus):
                        output = direct(receiver["matrix_units"], coarse)
                        error = squared(output, reference)
                        assert next(joint_iterator) == {"config": cid, "receiver": name, "source": sid,
                                                        "mask": mask, "code_units": list(coarse),
                                                        "output_units": output, "loss_units": error,
                                                        "certificate": flag}
                        assert not flag or fine_loss <= error
                        joint_count += 1
    finish(joint_iterator)
    graph = read(directory / "graph.json")
    expected_graph = {}
    for name in ("P", "F"):
        def edge(cid, mode):
            config = configs[int(cid[1:])]
            return edges[(cid, name, config["actions"].index(list(mode)))]["min"] >= 0
        witness_nodes = {str(sid): record for (cid, receiver, sid), record in output_rows.items()
                         if cid == "H3" and receiver == name and sources[(cid, sid)]["units"] in ([144, 176], [176, 144])}
        expected_graph[name] = {"joint": edge("H3", (3, 3)), "first": edge("H7", (3, 3)),
                                "second": edge("H8", (3, 3)), "after_first": edge("H3", (4, 3)),
                                "after_second": edge("H3", (3, 4)), "witness_nodes": witness_nodes}
        assert expected_graph[name]["joint"] and not expected_graph[name]["first"] and not expected_graph[name]["second"]
        assert expected_graph[name]["after_first"] and expected_graph[name]["after_second"]
        assert len(witness_nodes) == 2
        for sid, record in witness_nodes.items():
            source = sources[("H3", int(sid))]["units"]
            local = (4, 3) if source == [144, 176] else (3, 4)
            indices = [configs[3]["actions"].index(list(mode)) for mode in ((3, 3), local, (4, 4))]
            observed = [record["loss_units"][index] for index in indices]
            expected_losses = [0, 1024, 0] if name == "P" else [256, 1280 if local == (4, 3) else 1024, 0]
            assert observed == expected_losses
    assert graph == expected_graph
    scope = read(directory / "scope.json")
    assert scope["tie_parity_removed"] == {"h": [1, 1], "r": [1, 1], "k": [-1, 0], "gap": -4}
    assert scope["coarse_lattice_expanded"] == {"matrix_units": [[2, 2]], "source_units": [144, 144],
                                                "fine_units": [128, 128], "coarse_units": [32, 256],
                                                "fine_loss_units": 4096, "coarse_loss_units": 0}
    control = scope["coarse_lattice_expanded"]
    reference = direct(control["matrix_units"], control["source_units"])
    assert squared(direct(control["matrix_units"], control["fine_units"]), reference) == 4096
    assert squared(direct(control["matrix_units"], control["coarse_units"]), reference) == 0
    subset = [list(x) for x in source_grid(configs[0]) if all(xi % d == 0
              for xi, d in zip(x, configs[0]["fine_steps"], strict=True))]
    assert scope["fine_representable_subdomain"] == {"config": "H0", "receiver": "P",
                                                    "source_units": subset, "fine_loss_units": 0}
    assert any(value < 0 for value in certificate_index[("H0", "P")]["margins_twice"])
    assert scope["native_query_rejected"] is True
    for source in subset:
        sid = source_grid(configs[0]).index(tuple(source))
        assert output_rows[("H0", "P", sid)]["loss_units"][-1] == 0
    accounting = read(directory / "accounting.json")
    expected_accounting = {"receiver_preparation": [r["preparation"] for group in receivers.values() for r in group.values()],
                           "domain_hash_bytes": sum(len(encoded({k: v for k, v in c.items() if k != "domain_sha256"}))
                                                    for c in configs),
                           "certificate_preparation": [c["preparation"] for c in certificates],
                           "cache_serialized_bytes": len(encoded(certificates)),
                           "current_promise_word_reads": promise_reads, "current_promise_hash_bytes": promise_hash_bytes,
                           "cached_lookups": lookup_count, "controller_receiving_products": 0,
                           "validation_quantizer_word_reads": code_reads, "validation_profiles": profile_count,
                           "interpretation": "Logical counts only; no native cycles, energy or complete adaptive policy"}
    # Both preparation lists are serialized by their producer traversal order.
    expected_accounting["receiver_preparation"] = [receivers[width][name]["preparation"]
                                                  for width in ("2", "3") for name in COEFFICIENTS[width]]
    assert accounting == expected_accounting
    summary = {"configurations": len(configs), "receivers": 14, "sources": len(sources), "rows": len(output_rows),
               "profiles": profile_count, "joint_choices": joint_count, "pair_records": pair_count,
               "edges": len(edges), "witnesses": len(witnesses)}
    assert summary == read(directory / "producer.json")
    assert len(sources) == 4736 and len(output_rows) == 31744 and profile_count == 256000
    provenance = read(directory / "provenance.json")
    assert provenance == {"protocol_sha256": protocol,
                           "sources_sha256": {p: sha256(Path(p).read_bytes()).hexdigest() for p in SOURCE_PATHS},
                           "arithmetic": "Exact decoded Fraction; no native oracle"}

    first_source = next(record for (cid, _), record in sources.items()
                        if cid == "H0" and record["units"] == [144, 128])
    first_output = next(iter(output_rows.values()))
    damaged_metadata = copy.deepcopy(metadata)
    damaged_metadata["configs"].pop()
    damaged_source = copy.deepcopy(first_source)
    damaged_source["codes"][-1][0] += 32
    damaged_gram = copy.deepcopy(metadata)
    damaged_gram["receivers"]["2"]["F"]["gram_units"][0][0] += 1
    damaged_output = copy.deepcopy(first_output)
    damaged_output["outputs_units"][0][0] += 1
    damaged_loss = copy.deepcopy(first_output)
    damaged_loss["loss_units"][0] += 1
    damaged_certificate = copy.deepcopy(certificates[0])
    damaged_certificate["safe"][0] = not damaged_certificate["safe"][0]
    damaged_witness = copy.deepcopy(witnesses[0])
    damaged_witness["source"] += 1
    damaged_graph = copy.deepcopy(graph)
    damaged_graph["F"]["first"] = True

    def check_first_source(unit):
        check_source(unit, configs[0], first_source["source"], first_source["units"])

    def check_first_row(unit):
        receiver = receivers["2"][first_output["receiver"]]
        source = sources[("H0", 0)]
        check_row(unit, configs[0], receiver, 0, source["units"], source["codes"])

    def check_certificate(unit):
        assert unit == certificate_index[(unit["config"], unit["receiver"]["name"])]

    def check_graph(unit):
        assert unit == expected_graph

    faults = [("missing_configuration", damaged_metadata, check_metadata),
              ("source_code", damaged_source, check_first_source), ("gram", damaged_gram, check_metadata),
              ("output_units", damaged_output, check_first_row), ("loss", damaged_loss, check_first_row),
              ("certificate_flag", damaged_certificate, check_certificate),
              ("attaining_source", damaged_witness, lambda unit: check_witness(unit, configs, receivers, sources, output_rows)),
              ("joint_local_graph", damaged_graph, check_graph)]
    fault_units = [{"name": name, "unit": unit, "rejected": None} for name, unit, _ in faults]
    write(directory / "faults.json", fault_units)
    for record, (_, unit, validator) in zip(fault_units, faults, strict=True):
        try:
            validator(unit)
        except (AssertionError, ValueError, KeyError, IndexError):
            record["rejected"] = True
        else:
            record["rejected"] = False
        write(directory / "faults.json", fault_units)
        assert record["rejected"], record["name"]
    observation = {**summary, "pair_residuals": residual_count, "fault_rejections": len(faults),
                   "safe_edges": sum(edge["min"] >= 0 for edge in edges.values()),
                   "unsafe_edges": sum(edge["min"] < 0 for edge in edges.values()),
                   "promise_word_reads": promise_reads, "cached_lookups": lookup_count}
    write(directory / "audit-observations.json", observation)
    write(directory / "audit.json", {"status": "PASSED", "scope": "Complete frozen finite decoded corpus; general proofs and native semantics separate",
                                      "producer_imports": False, **observation})
    print(json.dumps({"status": "PASSED", **observation}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    arguments = parser.parse_args()
    try:
        run(arguments.directory, arguments.protocol_sha256)
    except BaseException:
        (arguments.directory / "audit-failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
