"""Check exact state inertia, the local decoder, and admissible prefix cases."""

import argparse
import json
from fractions import Fraction
from itertools import product
from math import cos, isclose, pi, sin, sqrt
from pathlib import Path

from stable_cut_state import DIGEST, load_protocol


PREFIX = {
    "zero-suffix": ([2, 0, 0], [0, 0, 0], 2),
    "missing-weak-lane": ([1, 0, 1], [1, 0, 0], None),
    "paid-weak-lane": ([1, 1, 1], [0, 1, 1], 1),
    "boundary-indefinite": ([1, 1, 0], [0, 0, 1], 1),
    "inaccessible-common-null": ([1, 1, 1], [1, 1, 0], None),
}


def laplacian_eigenvalue(k, n):
    if k == 0:
        return 0
    if 2*k == n:
        return 4
    if 6*k in (n, 5*n):
        return 1
    if 4*k in (n, 3*n):
        return 2
    if 3*k in (n, 2*n):
        return 3
    return 4*sin(pi*k/n)**2


def check_cyclic(item):
    n = item["size"]
    gain = Fraction(item["gain"])
    if item["receiver"] == "same-difference":
        expected = [n-1, 0, 1] if gain < 1 else [0, n-1, 1] if gain > 1 else [0, 0, n]
    else:
        expected = [0, 0, 0]
        for k in range(n):
            mu = laplacian_eigenvalue(k, n)
            if isinstance(mu, int):
                delta = 1-gain**2*mu
            else:
                delta = 1-float(gain**2)*mu
                assert abs(delta) > 1e-8
            expected[0 if delta > 0 else 1 if delta < 0 else 2] += 1
    assert item["inertia"] == expected


def check_prefix(item):
    expected = PREFIX[item["name"]]
    assert (item["inertia"], item["hidden"], item["minimum"]) == expected


def sources(n):
    for i in range(n):
        vec = [0]*n
        vec[i] = 1
        yield vec
    yield [1 if i%2 == 0 else -1 for i in range(n)]
    yield [(i%7)-3 for i in range(n)]


def check_blocks(item):
    n, size = item["size"], item["block"]
    b = n//size
    assert n%b == 0 and item["rank"] == b
    expected = sum(2*min(k,n-k) < b for k in range(n))
    assert item["optimal_at_gain"] == expected and 0 <= b-expected <= 1
    assert isclose(item["gain"], 1/sqrt(2-2*cos(pi/size)), rel_tol=1e-12)
    for row, source in zip(item["reconstructions"], sources(n), strict=True):
        assert row["decoded"] == source and len(row["sums"]) == len(row["edges"]) == b
        for i, block in enumerate(range(0,n,size)):
            vals = source[block:block+size]
            assert row["sums"][i] == sum(vals)
            assert row["edges"][i] == [y-x for x,y in zip(vals[:-1], vals[1:], strict=True)]
    if b%2 == 0:
        witness = item["even_witness"]
        assert witness is not None and isclose(witness, item["gain"], rel_tol=1e-12)
    else:
        assert item["even_witness"] is None


def check_population(records, fields, expected):
    got = [tuple(row[key] for key in fields) for row in records]
    assert len(set(got)) == len(got) and set(got) == set(expected)


def reject(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError("corrupted evidence was accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    spec = load_protocol()
    cyclic, prefix, blocks = (json.loads((args.directory / f"{name}.json").read_text())
                              for name in ("cyclic", "prefix", "blocks"))
    expected = list(product(spec["sizes"], spec["gains"], spec["outputs"]))
    check_population(cyclic, ("size", "gain", "receiver"), expected)
    check_population(prefix, ("name",), [(key,) for key in spec["prefix_cases"]])
    check_population(blocks, ("size", "block"), [(n,b) for n,b in product(spec["sizes"],spec["blocks"]) if n%b == 0])
    for row in cyclic:
        check_cyclic(row)
    for row in prefix:
        check_prefix(row)
    for row in blocks:
        check_blocks(row)
    changed = dict(cyclic[0], inertia=[0, 0, 0])
    reject(lambda: check_cyclic(changed))
    changed = dict(blocks[0], reconstructions=[dict(blocks[0]["reconstructions"][0], decoded=[]), *blocks[0]["reconstructions"][1:]])
    reject(lambda: check_blocks(changed))
    changed = dict(prefix[0], minimum=None)
    reject(lambda: check_prefix(changed))
    reject(lambda: check_population(cyclic[:-1], ("size", "gain", "receiver"), expected))
    audit = {"status":"complete", "protocol_sha256":DIGEST, "cyclic":len(cyclic), "prefix":len(prefix),
             "block_schedules":len(blocks), "block_reconstructions":sum(len(row["reconstructions"]) for row in blocks),
             "even_block_witnesses":sum(row["even_witness"] is not None for row in blocks), "controls":spec["controls"]}
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
