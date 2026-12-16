"""Joint preactivation/residual support for a fixed ReLU receiver."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile

from bf16_common_lattice import grouped
from conv_budgeted_issues import biases, blocks, round_group, weights


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-joint-relu-20261216/protocol.json"
TESTS = ("independent", "endpoints", "joint", "realized")


def previous(protocol):
    source = (ROOT / protocol["source"]).read_bytes()
    parent = (ROOT / protocol["parent"]).read_bytes()
    assert sha256(source).hexdigest() == protocol["source_sha256"]
    assert sha256(parent).hexdigest() == protocol["parent_sha256"]
    with zipfile.ZipFile(BytesIO(parent)) as archive:
        cases = json.loads(gzip.decompress(archive.read("cases.json.gz")))["cases"]
    return json.loads(source), cases


def support(total, absolute, low, high, gain):
    return (low + high) * total * gain + (high - low) * absolute * abs(gain)


def block_support(values, filters, mask, bits, size, denom, expected_header):
    header, residual = round_group(values, bits)
    assert header == expected_header
    destinations = 4 * len(filters)
    source_hi, low, high = [[0] * destinations for _ in range(3)]
    plus = [[0] * destinations for _ in range(denom + 1)]
    minus = [[0] * destinations for _ in range(denom + 1)]
    for start in range(0, len(values), size):
        x = values[start:start + size]
        e = residual[start:start + size]
        sx, se, ax, ae = sum(x), sum(e), sum(map(abs, x)), sum(map(abs, e))
        # Only absolute sums need lane-wise projections: signed sums
        # are integer linear combinations of sx and se.
        ps = [n*sx + denom*se for n in range(denom + 1)]
        pa = [denom * ae] + [
            sum(abs(n * a + denom * b) for a, b in zip(x, e, strict=True))
            for n in range(1, denom + 1)
        ]
        ms = [n*sx - (denom-n)*se for n in range(denom + 1)]
        ma = [denom * ae] + [
            sum(abs(n * a - (denom - n) * b) for a, b in zip(x, e, strict=True))
            for n in range(1, denom)
        ] + [denom * ax]
        for output, weights_row in enumerate(filters):
            slab = weights_row[start:start + size]
            lower, upper = min(slab), max(slab)
            for site,gain in enumerate(mask):
                index = 4 * output + site
                source_hi[index] += support(sx, ax, lower, upper, gain)
                high[index] += support(se, ae, lower, upper, gain)
                low[index] -= support(-se, ae, lower, upper, gain)
                for n in range(denom + 1):
                    plus[n][index] += support(ps[n], pa[n], lower, upper, gain)
                    minus[n][index] += support(ms[n], ma[n], lower, upper, gain)
    return dict(source=source_hi, lower=low, upper=high, plus=plus, minus=minus)


def relu(value):
    return max(0, value)


def prefix_grid(case, blocks, denom):
    reference, order = case["reference"], case["order"]
    actual_rows = {(row["receiver"], row["prefix"]): row["bounds"][-1]
                   for row in case["stats"]}
    length = len(reference)
    upper_source = [sum(block["source"][i] for block in blocks) for i in range(length)]
    radii_lo, radii_hi = [[0] * length for _ in range(2)]
    add_pos = [[0] * length for _ in range(denom+1)]
    add_neg = [[0] * length for _ in range(denom+1)]
    stats = []
    for prefix in range(len(order)+1):
        if prefix:
            block = blocks[order[prefix-1]]
            for i in range(length):
                radii_lo[i] += block["lower"][i]
                radii_hi[i] += block["upper"][i]
                for n in range(denom+1):
                    add_pos[n][i] += block["plus"][n][i] - n * block["source"][i]
                    add_neg[n][i] += block["minus"][n][i] - n * block["source"][i]
        for name,bias in biases(reference).items():
            bounds = [0,0,0,denom*actual_rows[name,prefix]]
            for i in range(length):
                z = upper_source[i]+bias[i]
                lo, hi = radii_lo[i], radii_hi[i]
                indep = denom*max(relu(z+hi)-relu(z),relu(z)-relu(z+lo))
                positive = [n*z + add_pos[n][i] for n in range(denom+1)]
                negative = [n*z + add_neg[n][i] for n in range(denom+1)]
                endpoints = max(0,min(positive[0],positive[-1]),min(negative[0],negative[-1]))
                joint = max(0,min(positive),min(negative))
                assert joint <= endpoints <= indep
                bounds[0] = max(bounds[0],indep)
                bounds[1] = max(bounds[1],endpoints)
                bounds[2] = max(bounds[2],joint)
            assert bounds[2] >= bounds[3]
            stats.append(dict(receiver=name,prefix=prefix,bounds=bounds))
    return stats


def evaluate(case, raw, source, spec):
    fields = ("key","bits","path","family")
    key = {field:case[field] for field in fields}
    filters = weights(256,source["active_outputs"],case["family"])
    args = list(blocks(raw,filters,source["active_outputs"],case["path"]))
    denom = spec["direction_denominator"]
    result = []
    for size in spec["weight_range_lanes"]:
        certified = [block_support(*block,case["bits"],size,denom,record["header"])
                     for block,record in zip(args,case["records"],strict=True)]
        stats = prefix_grid(case,certified,denom)
        if size == 256:
            assert [row["bounds"][0] for row in stats] == [
                denom*row["bounds"][2] for row in case["stats"]]
        common = {}
        for receiver,budget in product(("relu","threshold"),source["budget_denominators"]):
            select = {name:max(row["prefix"] for row in stats if row["receiver"]==receiver
                               and row["bounds"][index]*budget <= case["amplitude"]*denom)
                      for index,name in enumerate(TESTS)}
            common[f"{receiver}/{budget}"] = select
        result.append(dict(group=size,stats=stats,selected=common))
    return dict(**key,views=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    spec = json.loads(raw)
    source, cases = previous(spec)
    inputs = {key:[(a>>16,b>>16) for a,b in values] for archive in source["archives"]
              for key,values in grouped(archive,source)}
    report = [evaluate(case,inputs[tuple(case["key"])],source,spec) for case in cases]
    args.output.mkdir(parents=True,exist_ok=False)
    data = dict(protocol_sha256=sha256(raw).hexdigest(),cases=report)
    (args.output/"summary.json.gz").write_bytes(gzip.compress(
        json.dumps(data,separators=(",",":")).encode()+b"\n",mtime=0))
    print(f"Compared joint ReLU support on {len(report)} archived paths",flush=True)


if __name__ == "__main__":
    main()
