"""Independently replay integer rounding, signed intervals and ReLU budgets."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_lattice_promotion import AXIS, integer
from bf16_common_lattice import grouped


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-budgeted-issues-20261216/protocol.json"
G = ((2, 0, 0), (1, 1, 1), (1, -1, 1), (0, 0, 2))
POLICIES = ("l1", "centered", "received", "realized")


def filter_value(c, o, i, j, family):
    value = 1 + ((14+i)*c + 7*o + 5*i + 3*j) % 5
    positive = family != "signed" or (c+o+9*i+3*j) % 4 >= 2
    return value if positive else -value


def block_inputs(pairs, n, family, path):
    columns = []
    for index in range(0, len(pairs), 8):
        tile = [None] * 16
        for offset, (a,b) in enumerate(pairs[index:index+8]):
            tile[offset], tile[offset+8] = integer(a) << 15, integer(b) << 15
        columns.append(tile)
    channels = len(columns)
    if path == "im2col":
        for pixel in range(4):
            y, x = divmod(pixel, 2)
            for i,j in product(range(3), repeat=2):
                inputs = [column[4*(y+i)+x+j] for column in columns]
                weights = [[4*filter_value(c,o,i,j,family) for c in range(channels)] for o in range(n)]
                yield inputs, weights, [int(v==pixel) for v in range(4)]
    else:
        mask = ((1,1,1,0),(0,1,-1,-1))
        for a,b in product(range(4), repeat=2):
            operands = [sum(column[4*y+x]*sa*sb for (y,sa),(x,sb) in product(AXIS[a], AXIS[b]))
                        for column in columns]
            weights = [[sum(G[a][i]*G[b][j]*filter_value(c,o,i,j,family)
                            for i,j in product(range(3), repeat=2)) for c in range(channels)]
                       for o in range(n)]
            inverse = [mask[y][a]*mask[x][b] for y,x in product(range(2),repeat=2)]
            yield operands, weights, inverse


def round_independently(values, nbits):
    cap = 2 ** (nbits-1) - 1
    max_value = max(map(abs, values))
    shift = 148
    if max_value:
        shift = 0
        while cap << shift < max_value:
            shift += 1
    grain = 2**shift
    deltas = []
    for word in values:
        lo = word // grain
        hi = lo + 1
        nearest = min((lo,hi), key=lambda code: (abs(code*grain-word), code % 2))
        assert -cap <= nearest <= cap
        deltas.append(nearest*grain-word)
    return shift - 148, deltas


def expected_block(inputs, kernel, inverse, bits):
    header, residual = round_independently(inputs, bits)
    moments = [sum(inputs), sum(map(abs,inputs)), sum(residual), sum(map(abs,residual))]
    result = dict(header=header, moments=moments, reference=[], error=[], source_hi=[],
                  l1=[], lower=[], upper=[])
    for weight in kernel:
        for leg in inverse:
            scaled = [leg*w for w in weight]
            lower, upper = min(scaled), max(scaled)
            # Bound positive and negative error masses separately.
            p = sum(value for value in residual if value>0)
            q = -sum(value for value in residual if value<0)
            source_p = sum(value for value in inputs if value>0)
            source_q = -sum(value for value in inputs if value<0)
            bound = 2 * max(abs(lower), abs(upper)) * (p+q)
            src_l1 = 2 * max(abs(lower), abs(upper)) * (source_p+source_q)
            interval = max(-bound, 2*(lower*p-upper*q)), min(bound, 2*(upper*p-lower*q))
            expected = 2*sum(value*w for value,w in zip(inputs,scaled,strict=True))
            delta = 2*sum(value*w for value,w in zip(residual,scaled,strict=True))
            assert interval[0] <= delta <= interval[1]
            result["reference"].append(expected)
            result["error"].append(delta)
            result["l1"].append(bound)
            result["lower"].append(interval[0])
            result["upper"].append(interval[1])
            result["source_hi"].append(min(src_l1,2*(upper*source_p-lower*source_q)))
    return result


def verify(case,pairs,protocol):
    outputs = protocol["active_outputs"]
    expected = [expected_block(*data,case["bits"])
                for data in block_inputs(pairs,outputs,case["family"],case["path"])]
    assert case["records"] == expected, (case["key"], case["family"], case["path"], case["bits"])
    order = sorted(range(len(expected)),key=lambda i:(max(expected[i]["l1"]),i))
    assert order == case["order"]
    reference = [sum(block["reference"][i] for block in expected) for i in range(4*outputs)]
    source_hi = [sum(block["source_hi"][i] for block in expected) for i in range(4*outputs)]
    assert reference == case["reference"] and source_hi == case["upper_source"]
    assert case["amplitude"] == max(2**151,*map(abs,reference))
    optimum = defaultdict(int)
    received_rows = {(row["prefix"],row["receiver"]):row["bounds"] for row in case["stats"]}
    assert len(received_rows) == len(case["stats"]) == 2*(len(order)+1)
    for count in range(len(order)+1):
        chosen = [expected[index] for index in order[:count]]
        l1, centered = [], []
        for coordinate in range(4*outputs):
            lo = sum(block["lower"][coordinate] for block in chosen)
            hi = sum(block["upper"][coordinate] for block in chosen)
            l1.append(sum(block["l1"][coordinate] for block in chosen))
            centered.append(max(abs(lo), abs(hi)))
        for receiver in ("relu","threshold"):
            closed = realized = 0
            for coordinate in range(4*outputs):
                lo = sum(block["lower"][coordinate] for block in chosen)
                hi = sum(block["upper"][coordinate] for block in chosen)
                bias = 0 if receiver=="relu" else -reference[coordinate//4*4+1]
                upper = source_hi[coordinate]+bias
                pre = reference[coordinate]+bias
                core = sum(block["error"][coordinate] for block in chosen)
                # Independent check of the extremum with both interval
                # endpoints and the bend of either piecewise affine term.
                args = (upper, min(0,upper), min(-lo,upper), min(-hi,upper))
                closed = max(closed, *(abs(max(0,x+e)-max(0,x)) for x in args for e in (lo,hi)))
                realized = max(realized,abs(max(0,pre+core)-max(0,pre)))
            bounds = [max(l1), max(centered), closed, realized]
            assert bounds == received_rows[count,receiver]
            for denom in protocol["budget_denominators"]:
                for index,name in enumerate(POLICIES):
                    if bounds[index]*denom <= case["amplitude"]:
                        optimum[receiver,denom,name] = count
    for receiver,denom,name in product(("relu","threshold"), protocol["budget_denominators"], POLICIES):
        narrow = optimum[receiver,denom,name]
        issues = 2*len(expected)-narrow
        recorded = case["selected"][f"{receiver}/{denom}"][name]
        assert recorded == dict(narrow=narrow,issues=issues,lhs_bytes=256*issues,
                                scale_bytes=2*narrow,external_returns=512*issues)
    assert case["local_returns"] == 512*(4 if case["path"]=="im2col" else 16)


def require_rejection(case,pairs,protocol,edits):
    try:
        verify(case | edits,pairs,protocol)
    except AssertionError:
        return
    raise AssertionError(f"Corrupted witness accepted: {tuple(edits)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol_bytes = PROTOCOL.read_bytes()
    protocol = json.loads(protocol_bytes)
    report = json.loads(gzip.decompress((args.directory / "cases.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol_bytes).hexdigest()
    data = {}
    for spec in protocol["archives"]:
        for key,source in grouped(spec,protocol):
            assert all(value & 65535 == 0 for pair in source for value in pair)
            data[key] = [(a>>16,b>>16) for a,b in source]

    records = report["cases"]
    expected = set(product(data,protocol["weight_families"],protocol["widths"],("im2col","winograd")))
    assert {(tuple(row["key"]),row["family"],row["bits"],row["path"]) for row in records} == expected
    assert len(records) == len(expected)
    totals, ranking, examples = defaultdict(Counter), Counter(), {}
    pairs = {}
    for case in records:
        verify(case,data[tuple(case["key"])],protocol)
        pairs.setdefault((tuple(case["key"]),case["family"],case["bits"]),{})[case["path"]] = case
        family = "LTX" if case["key"][0].startswith("LTX") else "SANA"
        for budget,choices in case["selected"].items():
            counter = totals[f"{family}/{case['family']}/{case['bits']}/{case['path']}/{budget}"]
            counter["cases"] += 1
            counter["baseline_issues"] += 2*len(case["records"])
            for name,metrics in choices.items():
                counter[name+"/issues"] += metrics["issues"]
                counter[name+"/narrow"] += metrics["narrow"]
                counter[name+"/all_narrow"] += int(metrics["narrow"]==len(case["records"]))
            if choices["centered"]["narrow"] > choices["l1"]["narrow"]:
                counter["centered_improves"] += 1
                examples.setdefault("centered_improves",dict(key=case["key"], family=case["family"],
                                                             path=case["path"], bits=case["bits"],
                                                             budget=budget, choices=choices))
            if choices["received"]["narrow"] > choices["centered"]["narrow"]:
                counter["receiver_improves"] += 1

    for paths in pairs.values():
        direct, winograd = paths["im2col"], paths["winograd"]
        assert direct["reference"] == winograd["reference"] and direct["amplitude"] == winograd["amplitude"]
        for budget in direct["selected"]:
            for name in POLICIES:
                d, w = direct["selected"][budget][name], winograd["selected"][budget][name]
                # Shared bus: LHS + exponent bytes + either per-issue
                # returns or locally summed complete returns.
                for boundary in ("local","external"):
                    left = d["lhs_bytes"]+d["scale_bytes"]+(direct["local_returns"] if boundary=="local" else d["external_returns"])
                    right = w["lhs_bytes"]+w["scale_bytes"]+(winograd["local_returns"] if boundary=="local" else w["external_returns"])
                    winner = "im2col" if left<right else "winograd" if right<left else "tie"
                    key = f"{direct['bits']}/{budget}/{name}/{boundary}/{winner}"
                    ranking[key] += 1

    first = records[0]
    source_pairs = data[tuple(first["key"])]
    require_rejection(first,source_pairs,protocol,{"amplitude":1})
    require_rejection(first,source_pairs,protocol,{"order":list(reversed(first["order"]))})
    require_rejection(first,source_pairs,protocol,{"upper_source":[0]*len(first["upper_source"])})
    result = dict(cases=len(records),paired_cases=len(pairs),rejected=3,
                  totals={key:dict(value) for key,value in sorted(totals.items())},
                  ranking=dict(sorted(ranking.items())),examples=examples)
    (args.directory / "audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(f"Verified {result['cases']} complete receiving certificates and {result['paired_cases']} paired references",
          flush=True)


if __name__ == "__main__":
    main()
