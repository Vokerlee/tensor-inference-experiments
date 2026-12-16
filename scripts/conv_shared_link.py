"""Project a two-resource service bound on archived decoder call shapes."""

import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'data/conv-shared-link-20261216/protocol.json'


def encoded(value):
    return [value.numerator, value.denominator]


def best_schedules(points, cohort):
    """Find the fluid optimum and a feasible integer mix of at most two paths."""
    single = min(range(len(points)), key=lambda index: (max(points[index]), index))
    pure_cost = max(points[single])
    fluid = (pure_cost, single, single, Fraction(0))
    finite = (cohort * pure_cost, single, single, 0)
    for first, second in combinations(range(len(points)), 2):
        x, y = points[first]
        u, v = points[second]
        if (x - y) * (u - v) >= 0:
            continue
        fraction = Fraction(x - y, (x - y) - (u - v))
        fluid = min(fluid, (x + fraction * (u - x), first, second, fraction))
        steps = fraction * cohort
        lower = steps.numerator // steps.denominator
        for count in (lower, lower + 1):
            cost = max(x * (cohort - count) + u * count, y * (cohort - count) + v * count)
            finite = min(finite, (cost, first, second, count))
    return {
        'pure': [pure_cost, single],
        'fluid': [encoded(fluid[0]), fluid[1], fluid[2], encoded(fluid[3])],
        'two_path_cohort': list(finite),
    }


def records(protocol, archive):
    output_tokens = protocol['return_fp32_bytes'] // protocol['issue_lhs_bytes']
    assert output_tokens * protocol['issue_lhs_bytes'] == protocol['return_fp32_bytes']
    for model in archive['models']:
        for operator in model['operators']:
            for case in operator['cases']:
                rows = case['alternatives']
                issues = [row['core_partial_vectors'] for row in rows]
                for retirement in protocol['retirement_modes']:
                    returns = ([row['core_output_vectors_if_k_retained_internally'] for row in rows]
                               if retirement == 'local_k' else issues)
                    link = [issue + output_tokens * returned
                            for issue, returned in zip(issues, returns, strict=True)]
                    for ratio in protocol['ratios_link_tokens_per_issue']:
                        points = list(zip((ratio * issue for issue in issues), link, strict=True))
                        yield {
                            'model': model['model'],
                            'call': operator['call_index'],
                            'macs': operator['macs'],
                            'reduction': case['reduction'],
                            'retirement': retirement,
                            'ratio': ratio,
                            'axes': [row['axes'] for row in rows],
                            'points': points,
                            **best_schedules(points, protocol['group_calls']),
                        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_bytes())
    archive = (ROOT / protocol['axis_archive']).read_bytes()
    assert sha256(archive).hexdigest() == protocol['axis_archive_sha256']
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'cases.jsonl').open('w', encoding='utf-8') as output:
        for row in records(protocol, json.loads(gzip.decompress(archive))):
            print(json.dumps(row, separators=(',', ':')), file=output)


if __name__ == '__main__':
    main()
