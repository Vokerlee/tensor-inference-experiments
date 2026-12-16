"""Bound post-ReLU pair receivers under coupled convolution errors."""

import argparse
import gzip
from itertools import product
import json
from pathlib import Path

from conv_budgeted_issues import biases
from conv_lend_link_slots import evaluate
from conv_receiver_energy import ceil_root, dot, inputs, prepare, source_packets
from conv_receiver_schedule import compile_program


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/conv-monotone-pair-20261216/protocol.json"
LINK = ROOT / "data/conv-arbitrated-link-20261216/protocol.json"
MODES = ("im2col", "winograd", "shared")
JOINS = ("contrast", "sum")


def relu(value):
    return max(0, value)


def contrast_high(zx, zy, rx, ry, difference):
    # On a feasible x slice, the contrast is maximized at the
    # smallest y. All calculations here use twice-error units.
    extent = 2 * min(rx, ry + difference)
    lo, hi = -extent, extent
    kink = 2 * (difference - ry)
    positions = [lo, hi, kink, -2*zx, 2*(difference-zy)]
    result = []
    for position in positions:
        x = max(lo, min(hi, position))
        y = max(-2*ry, x - 2*difference)
        result.append(relu(2*zx+x) - relu(2*zy+y))
    return max(result)


def sum_interval(zx, zy, rx, ry, total):
    extent = 2 * min(rx, ry + total)
    lo, hi = -extent, extent
    top_positions = [lo, hi, 2*(total-ry), -2*zx, 2*(total+zy)]
    low_positions = [lo, hi, 2*(ry-total), -2*zx, 2*(zy-total)]
    lower, upper = [], []
    for position in low_positions:
        x = max(lo, min(hi, position))
        y = max(-2*ry, -2*total-x)
        lower.append(relu(2*zx+x) + relu(2*zy+y))
    for position in top_positions:
        x = max(lo, min(hi, position))
        y = min(2*ry, 2*total-x)
        upper.append(relu(2*zx+x) + relu(2*zy+y))
    return min(lower), max(upper)


def compare_pair(zx, zy, a, b, d, s, join):
    if join == "contrast":
        nominal = 2 * (relu(zx) - relu(zy))
        return max(contrast_high(zx, zy, a, b, d) - nominal,
                   contrast_high(zy, zx, b, a, d) + nominal)
    nominal = 2 * (relu(zx) + relu(zy))
    low, high = sum_interval(zx, zy, a, b, s)
    return max(nominal - low, high - nominal)


def packet_pair(matrix, error, i, structured):
    left, right = matrix[i:i+2]
    energy = dot(error, error)
    a, b = [ceil_root(energy * dot(row, row)) for row in (left, right)]
    if structured:
        if not a or not b:
            radii = [a, b, a+b, a+b]
        else:
            assert a == b
            equal = left == right
            assert equal or all(x == -y for x,y in zip(left, right, strict=True))
            radii = [a, b, 0 if equal else 2*a, 2*a if equal else 0]
    else:
        d = energy * sum((x-y)**2 for x,y in zip(left, right, strict=True))
        s = energy * sum((x+y)**2 for x,y in zip(left, right, strict=True))
        radii = [a, b, ceil_root(d), ceil_root(s)]
    return radii, [dot(left, error), dot(right, error)]


def replay(prepared, order, mode, reference):
    matrices, _, errors = prepared
    size = len(reference) // 2
    terms = [[packet_pair(m, e, 2*i, mode != "shared") for i in range(size)]
             for m,e in zip(matrices, errors, strict=True)]
    profiles = {label: [z+b for z,b in zip(reference, shift, strict=True)]
                for label, shift in biases(reference).items()}
    radii = [[0, 0, 0, 0] for _ in range(size)]
    realized = [[0, 0] for _ in range(size)]
    stages = []
    for packet in [None, *order]:
        if packet is not None:
            for i, (bounds, err) in enumerate(terms[packet]):
                radii[i] = [a+b for a,b in zip(radii[i], bounds, strict=True)]
                realized[i] = [a+b for a,b in zip(realized[i], err, strict=True)]
        record = {}
        for (bias, zs), join in product(profiles.items(), JOINS):
            parts = []
            sign = 1 if join == "sum" else -1
            for i, ((a,b,d,s), (e,f)) in enumerate(zip(radii, realized, strict=True)):
                zx, zy = zs[2*i:2*i+2]
                box = compare_pair(zx, zy, a, b, a+b, a+b, join)
                strip = compare_pair(zx, zy, a, b, min(d,a+b), min(s,a+b), join)
                exact = 2*abs(relu(zx+e) - relu(zx) + sign*(relu(zy+f) - relu(zy)))
                assert exact <= strip <= box
                parts.append([box, strip, exact])
            record[f"{bias}/{join}"] = list(map(max, zip(*parts, strict=True)))
        stages.append(record)
    return stages


def choose(stages, amplitude, denominator):
    return {f"{scope}/{k}": [max(i for i, state in enumerate(stages) if state[scope][j] * k <= 2*amplitude)
                            for j in range(3)]
            for scope,k in product(stages[0], denominator)}


def fixtures(spec):
    result = []
    for (a,b,c,d), (x,y), join in product(product(spec["fixture_radii"], repeat=4),
                                          product(spec["fixture_levels"], repeat=2), JOINS):
        rx, ry = a+c+d, b+c+d
        difference, total = a+b+2*d, a+b+2*c
        result.append((a,b,c,d,x,y,join,compare_pair(x,y,rx,ry,difference,total,join)))
    return result


def timing_targets(cases):
    for case in cases:
        if case["bits"] != 8:
            continue
        signature = "relu/contrast/32"
        direct, wino = [case["selection"][mode][signature] for mode in ("im2col", "winograd")]
        difference = [(72-a-32+b)*256-12*512 for a,b in zip(direct[:2], wino[:2], strict=True)]
        if difference[0] * difference[1] < 0:
            yield case


def relaxed_bound(program, ticks):
    ends, link = [], 0
    for event in program.events:
        start = max((ends[source]+lag for source,lag in event.parents),default=0)
        duration = ticks if event.kind in "FR" else event.duration
        ends.append(start+duration)
        if event.kind in "FR":
            link += ticks
    return max(ends[-1],link)


def timed(cases, cfg):
    link = json.loads(LINK.read_bytes())
    settings = cfg["timing"]
    results = []
    for case in timing_targets(cases):
        for mode, policy, rate in product(("direct","external","local"),("box","strip"),settings["rates"]):
            arch = "im2col" if mode == "direct" else "winograd"
            prefix = case["selection"][arch]["relu/contrast/32"][policy=="strip"]
            mask = case["order"][arch][:prefix]
            setup = dict(mode=mode, policy=policy, receiver="relu_then_contrast", rate=rate,
                         result_bytes=settings["result_bytes"])
            program, _, _ = compile_program(setup,[case],settings,link,masks=[mask])
            ticks = settings["token_ticks"]
            samples = {}
            for calendar in settings["calendars"]:
                ends, _, _ = evaluate(program,calendar,ticks,lending=True)
                samples[calendar] = ends[program.faces[-1][-1]]
            results.append(dict(key=case["key"], family=case["family"], mode=mode, policy=policy,
                                rate=rate, mask=mask, lower=relaxed_bound(program,ticks), results=samples))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    cfg = json.loads(DATA.read_bytes())
    _, source, prior, captures = inputs()
    rows = {(tuple(row["key"]), row["family"], row["bits"], row["path"]): row for row in prior}
    results = []
    pixels = tuple(4*(y+i)+x+j for y,x,i,j in product(range(2), range(2), range(3), range(3)))
    for (key,family,bits,mode), row in rows.items():
        if mode != "im2col":
            continue
        counterpart = rows[key,family,bits,"winograd"]
        reference = row["reference"]
        assert reference == counterpart["reference"] and row["amplitude"] == counterpart["amplitude"]
        native = {mode: prepare(captures[key], family, source["active_outputs"], bits, mode)
                  for mode in MODES[:2]}
        native["shared"] = source_packets(native["im2col"])
        order = {"im2col": row["order"], "winograd": counterpart["order"],
                 "shared": list(dict.fromkeys(pixels[j] for j in row["order"]))}
        stages = {path: replay(native[path], order[path], path, reference) for path in MODES}
        selection = {path: choose(views, row["amplitude"], cfg["denominators"]) for path,views in stages.items()}
        for view in stages["shared"][-1]:
            assert stages["shared"][-1][view][-1] == stages["im2col"][-1][view][-1]
        results.append(dict(key=key, family=family, bits=bits, amplitude=row["amplitude"],
                            order=order, stages=stages, selection=selection))
    target.mkdir(parents=True, exist_ok=False)
    payload = dict(cases=results, fixtures=fixtures(cfg), timed=timed(results,cfg))
    (target/"summary.json.gz").write_bytes(gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0))
    print(f"Compared {len(results)} matched post-ReLU receiving cases", flush=True)


if __name__ == "__main__":
    main()
