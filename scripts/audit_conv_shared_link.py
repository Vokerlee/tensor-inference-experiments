"""Rebuild work from decoder profiles and independently certify two-resource bounds."""

import argparse
from collections import defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from math import prod
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/conv-shared-link-20261216/protocol.json'


def ceil_div(value, divisor):
    return -(-value // divisor)


def shapes(protocol):
    for path, digest in protocol['profiles'].items():
        raw = (ROOT / path).read_bytes()
        assert sha256(raw).hexdigest() == digest
        profile = json.loads(gzip.decompress(raw))
        for call_index, call in enumerate(profile['geometry']['convolution_calls']):
            kernel = call['kernel']
            if (call['dimensions'] not in (2, 3) or call['groups'] != 1
                    or set(kernel) - {1, 3} or set(call['stride'] + call['dilation']) != {1}):
                continue
            transformable = [axis for axis, width in enumerate(kernel) if width == 3]
            if not transformable:
                continue
            batch, output_channels, *sizes = call['output_shape']
            assert output_channels == call['outputs']
            assert call['macs'] == batch * output_channels * prod(sizes) * call['channels'] * prod(kernel)
            for reduction, retirement, ratio in product(
                    (128, 256), protocol['retirement_modes'], protocol['ratios_link_tokens_per_issue']):
                axes_list = []
                points = []
                for count in range(len(transformable) + 1):
                    for axes in combinations(transformable, count):
                        extents = [ceil_div(size, 2) if axis in axes else size
                                   for axis, size in enumerate(sizes)]
                        planes = batch * prod(extents) * ceil_div(output_channels, 128) * 4**count
                        terms = call['channels'] * prod(kernel) // (3**count)
                        partials = planes * ceil_div(terms, reduction)
                        returns = planes if retirement == 'local_k' else partials
                        axes_list.append(list(axes))
                        points.append([ratio * partials, partials + 2 * returns])
                label = (profile['model'], call_index, reduction, retirement, ratio)
                yield label, (axes_list, points, call['macs'])


def prove_fluid(points, raw):
    cost, first, second, fraction = raw
    value = Fraction(*cost)
    fraction = Fraction(*fraction)
    assert 0 <= fraction <= 1
    assert 0 <= first < len(points) and 0 <= second < len(points)
    assert max(a + fraction * (b - a) for a, b in zip(points[first], points[second], strict=True)) == value
    # Each candidate must cost at least value under some common convex
    # weighting of the two resources. This lower bounds every mixture.
    lower, upper = Fraction(0), Fraction(1)
    for compute, link in points:
        if compute > link:
            lower = max(lower, (value - link) / (compute - link))
        elif compute < link:
            upper = min(upper, (value - link) / (compute - link))
        else:
            assert link >= value
    assert lower <= upper
    return value


def audit_row(row, expected, cohort):
    axes, points, macs = expected
    assert (row['axes'], row['points'], row['macs']) == (axes, points, macs)
    pure, single = row['pure']
    assert max(points[single]) == pure == min(map(max, points))
    fluid = prove_fluid(points, row['fluid'])
    cost, first, second, count = row['two_path_cohort']
    assert 0 <= count <= cohort
    assert cost == max(a * (cohort - count) + b * count
                       for a, b in zip(points[first], points[second], strict=True))
    for (x, y), (u, v) in combinations(points, 2):
        assert all(cost <= max(x * stay + u * (cohort - stay), y * stay + v * (cohort - stay))
                   for stay in range(cohort + 1))
    assert fluid * cohort <= cost <= pure * cohort
    return fluid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    frozen = PROTOCOL.read_bytes()
    protocol = json.loads(frozen)
    cohort = protocol['group_calls']
    assert (protocol['issue_lhs_bytes'], protocol['return_fp32_bytes']) == (256, 512)
    expected = dict(shapes(protocol))
    summary = defaultdict(lambda: defaultdict(int))
    first_row = None
    with (args.directory / 'cases.jsonl').open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            label = tuple(row[key] for key in ('model', 'call', 'reduction', 'retirement', 'ratio'))
            target = expected.pop(label)
            fluid = audit_row(row, target, cohort)
            pure = row['pure'][0]
            finite = row['two_path_cohort'][0]
            direct = max(row['points'][0])
            record = summary[(label[0], *label[2:])]
            record['calls'] += 1
            record['macs'] += row['macs']
            record['direct_cost'] += direct * cohort
            record['pure_cost'] += pure * cohort
            record['two_path_cohort_cost'] += finite
            record['pure_transform_strict_mac_coverage'] += row['macs'] if pure < direct else 0
            record['fluid_mix_strict_calls'] += int(fluid < pure)
            record['fluid_mix_strict_mac_coverage'] += row['macs'] if fluid < pure else 0
            record['finite_mix_strict_calls'] += int(finite < pure * cohort)
            record['finite_mix_strict_mac_coverage'] += row['macs'] if finite < pure * cohort else 0
            if first_row is None:
                first_row = (row, target)
    assert not expected and first_row is not None
    row, target = first_row
    controls = {
        'bad link demand': dict(row, points=[[0, 0], *row['points'][1:]]),
        'unsupported fluid bound': dict(row, fluid=[[0, 1], *row['fluid'][1:]]),
        'wrong cohort cost': dict(row, two_path_cohort=[0, *row['two_path_cohort'][1:]]),
    }
    for name, broken in controls.items():
        try:
            audit_row(broken, target, cohort)
        except AssertionError:
            continue
        raise AssertionError(f'Undetected corruption: {name}')
    result = {
        'protocol_sha256': sha256(frozen).hexdigest(),
        'cases': sum(row['calls'] for row in summary.values()),
        'corruptions_rejected': list(controls),
        'summary': [dict(model=key[0], reduction=key[1], retirement=key[2], ratio=key[3], **values)
                    for key, values in sorted(summary.items())],
    }
    (args.directory / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f"Verified {result['cases']} call projections and {len(controls)} corruptions", flush=True)


if __name__ == '__main__':
    main()
