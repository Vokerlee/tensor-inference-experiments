#!/usr/bin/env python3
"""Bound extra shared-weight loading against saved vector interface capacity.

This explicit schedule reloads a full K256/N128 INT8 shared-weight plane
for every paired M tile. It intentionally ignores reuse across M tiles and
loads even if that tile selects no fast rows. These are conservative
capacity scenarios, not measured traffic, time or energy. A receiver may
have different RHS/LHS costs and may retain partial results internally.
"""

import argparse
import json
from math import ceil
from pathlib import Path

from report_headroom_temporal import documents
from report_winograd import write_table


def extra_weight_capacity(call, tile_rows):
    if tile_rows < 1:
        raise ValueError('positive streamed row tile required')
    batch, channels, _, _, _ = call['input_shape']
    _, outputs, time, height, width = call['output_shape']
    paired_tiles = (time // 2) * ceil(batch * height * width / tile_rows)
    return paired_tiles * ceil(9 * channels / 256) * ceil(outputs / 128) * 256 * 128


def scenario(calls, tile_rows):
    direct = sum(row['direct_reuse_partial_vectors'] for row in calls)
    issued = sum(row['integer_partial_vectors'] for row in calls)
    if not 0 <= issued <= direct:
        raise ValueError('valid five-product versus direct-reuse work required')
    extra = sum(extra_weight_capacity(row, tile_rows) for row in calls)
    saved = direct - issued
    return {'M_tile': tile_rows, 'direct_reuse_vectors': direct, 'five_vectors': issued,
            'saved_vectors': saved, 'saved_LHS_capacity_bytes': saved * 256,
            'extra_RHS_capacity_bytes_full_reload': extra,
            'net_input_capacity_bytes': saved * 256 - extra,
            'break_even_RHS_energy_per_byte_over_LHS': saved * 256 / extra if extra else None,
            'saved_FP32_partial_capacity_bytes_if_emitted': saved * 512}


def generate(archives, output, tiles):
    rows = []
    for archive in archives:
        for name, _, report in documents(archive):
            settings = report.get('settings', {})
            if (settings.get('temporal_algorithm') != 'two-tap' or settings.get('force_direct')
                    or settings.get('k_order') != 'tap-major' or settings.get('weight_bits') != 7):
                continue
            for case in report['cases']:
                rows.extend({'campaign': name, 'case': case['case'], **scenario(case['calls'], tile)} for tile in tiles)
    if not rows:
        raise ValueError('at least one matched tap-major W7 five-product case required')
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / 'scenarios.csv', rows)
    (output / 'summary.json').write_text(json.dumps({
        'schema': 1, 'source_archives': [str(path) for path in archives], 'scenarios': len(rows),
        'assumptions': [
            'INT8 K256/N128 shared-weight capacity32768B, LHS vector capacity256B',
            'One full extra plane loaded for every paired M tile/K/N, including unselected tiles',
            'No extra shared plane for native single-output tails',
            'Per-row code selection is invariant to M batching; weight-load schedule changes with M',
            'Bytes are interface capacity, not a reconstruction of actual bank/DRAM transfers',
            'Break-even ratio compares only RHS versus saved LHS energy per byte',
            'Transforms, compaction, setup latency, raw-source scans, vector operations and overlap are unpriced',
            'Optional FP32 partial-output capacity assumes every issued vector emits128 scalars',
            'No chip cycles, energy, photonic conversion costs or CUDA timing inferred',
        ],
    }, indent=2) + '\n')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, action='append', required=True)
    parser.add_argument('--tile', type=int, action='append')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    generate(args.archive, args.output, args.tile or [32, 64, 128, 256, 512, 1024, 2048])


if __name__ == '__main__':
    main()
