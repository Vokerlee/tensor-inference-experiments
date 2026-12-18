"""Verify causal spatial precision credit on matched archived LTX convolutions."""

import argparse
from array import array
from collections import Counter
import gzip
from itertools import product
import json
from math import fsum, isclose
from pathlib import Path

from audit_ltx_return_cut import frozen_quality, score
from ltx_banked_lowering_schedule import MODES, load_ledger
from ltx_common_mode_gate import NATIVE, read_files
from ltx_inverse_precision_state import read_operator
from ltx_lowering_receiver_comparison import ARCHIVE
from ltx_norm2_lowering_comparison import normal
from ltx_return_codec import horizontal, spatial
from ltx_return_cut_service import ORDERS, service
from ltx_sparse_result_frontier import archive_row
from spatial_credit_service import SCAN_PASSES, replay
from spatial_precision_credit import MENU, OBSERVERS, controls, decide, panel


DIVISORS = (128, 256)
METHODS = tuple(product(DIVISORS, OBSERVERS, (False, True)))
CAPACITIES = (16*1024, 36*1024, 36*1024+127, 36*1024+128, 64*1024)
LINK_WIDTHS = (64, 128, 160, 192)


def source_vectors(call, region, planes, bias, direct):
    channels, regions = call['outputs'], call['samples']
    start = region * 32 * channels
    for tile in range(8):
        offset = archive_row(MODES[1], region, regions, tile, 0)
        positions = [archive_row(MODES[0], 0, 1, tile, position) for position in range(4)]
        for start_channel in range(0, channels, 128):
            stop_channel = start_channel + 128
            products = []
            for plane in range(16):
                address = (plane * regions * 8 + offset) * channels + start_channel
                products.append(planes[address:address + 128])
            yield tile, start_channel // 128, positions, {
                'direct': [direct[start + start_channel*32 + pos:start + stop_channel*32 + pos:32]
                           for pos in positions],
                'spatial': spatial(horizontal(products), bias[start_channel:stop_channel]),
            }


def schedules(channels, panels, cut, paths):
    profiles = []
    for cap, width in product(CAPACITIES, LINK_WIDTHS):
        base = {}
        for mode in MENU:
            options = [service(channels, panels, cut, mode, order, 1, 1, width, cap)
                       for order in ORDERS]
            base[mode] = min((item for item in options if item is not None),
                             key=lambda item: (item['ticks'], item['rhs'], item['order']))
        adaptive = {}
        for k, observer, pooled in METHODS:
            formats = paths[k, observer, pooled]
            options = [replay(channels, panels, cut, formats, order, width, cap,
                              SCAN_PASSES[observer], pooled) for order in ORDERS]
            name = '/'.join((str(k), observer, 'shared' if pooled else 'local'))
            adaptive[name] = min((item for item in options if item is not None),
                                 key=lambda item: (item['ticks'], item['rhs'], item['order']))
        profiles.append(dict(cap_bytes=cap, width=width, fixed=base, adaptive=adaptive))
    return profiles


def evaluate(call, sources, common, want):
    channels = call['outputs']
    extent = 32 * channels
    baseline = array('f', [0]) * extent
    fixed = {name: array('f', [0]) * extent for name in MENU}
    variants = {key: array('f', [0]) * extent for key in METHODS}
    formats = {key: {} for key in METHODS}
    credits = {key: [0] * 32 for key in METHODS}
    true_slack = {key: [0] * 32 for key in METHODS}
    changed = Counter()
    for tile, segment, positions, vectors in sources:
        group = {key: [] for key in METHODS}
        for pos, original in zip(positions, vectors, strict=True):
            selection = slice(segment * 4096 + pos, (segment + 1) * 4096 + pos, 32)
            baseline[selection] = array('f', original)
            mass, estimates, candidates = panel(original)
            for mode in MENU:
                fixed[mode][selection] = array('f', candidates[mode])
            for key, output in variants.items():
                k, observer, pooled = key
                old = credits[key][pos] if pooled else 0
                mode, credit = decide(old, mass, estimates[observer], k)
                credits[key][pos] = credit
                true_slack[key][pos] += mass - (k + 1)**2 * estimates['exact'][mode]
                assert 0 <= credit <= true_slack[key][pos]
                output[selection] = array('f', candidates[mode])
                group[key].append(mode)
                if pooled and mode != group[k, observer, False][-1]:
                    changed[key] += 1
        for key in METHODS:
            formats[key][tile, segment] = group[key]
    signal = fsum(value * value for pos in range(32) for value in normal(baseline[pos::32])[0])
    adaptive = {}
    for (k, observer, pooled), values in variants.items():
        extra = score(values, baseline, channels)[1]
        native = score(values, want, channels)[1]
        assert k*k*extra <= signal
        key = '/'.join((str(k), observer, 'shared' if pooled else 'local'))
        counts = Counter(mode for group in formats[k, observer, pooled].values() for mode in group)
        adaptive[key] = dict(extra=extra/signal, error=native/common, formats=counts,
                             changed=changed[k, observer, pooled])
    fixed_scores = {key: score(values, want, channels)[1] / common for key, values in fixed.items()}
    return adaptive, fixed_scores, formats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    source_quality = frozen_quality()
    ledger = load_ledger()
    reported = []
    profile_rows = {}
    encoded, native = read_files(ARCHIVE), read_files(NATIVE)
    for call in ledger['operators']:
        if not call['layer'].endswith('.conv1.conv'):
            continue
        planes, bias, reference, direct, _ = read_operator(call, encoded, native)
        extent = 32 * call['outputs']
        for region in sorted({0, call['samples'] - 1}):
            audit = source_quality[call['operator'], region]
            common = audit['reference']['norm2']
            want = reference[region*extent:(region+1)*extent]
            for cut, name in (('direct', 'direct'), ('spatial', 'horizontal32')):
                values = ((tile, segment, positions, kinds[cut])
                          for tile, segment, positions, kinds
                          in source_vectors(call, region, planes, bias, direct))
                adaptive, fixed, formats = evaluate(call, values, common, want)
                assert isclose(fixed['fp32']*common, audit['errors'][name]['norm2'],
                               rel_tol=1e-11, abs_tol=1e-20)
                profiles = schedules(call['channels'], call['outputs']//128, cut, formats)
                for profile in profiles:
                    fixed_profiles = profile.pop('fixed')
                    key = f"{call['channels']}/{call['outputs']}/{cut}/{profile['cap_bytes']}/{profile['width']}"
                    assert profile_rows.setdefault(key, fixed_profiles) == fixed_profiles
                    profile['fixed_key'] = key
                reported.append(dict(operator=call['operator'], region=region, cut=cut,
                                     adaptive=adaptive, fixed=fixed, profiles=profiles))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(controls=checks, cases=reported, fixed_profiles=profile_rows)
    args.output.write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
