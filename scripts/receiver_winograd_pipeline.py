"""One physically distinct comparator with shared separable Winograd transforms."""

from collections import defaultdict
from itertools import product

from conv_bank_deadlines import SUPPORT
from paired_convolution_lowering import OUTPUT
from receiver_bank_service import retime_reads, retained
from spatial_receiver_issue_floor import ceil_ratio


def schedule_input(ops, reads, transform_rate, cast_rate):
    """Two dedicated transform lanes, followed by ordered scale/cast."""
    row_done, row_last_use = {}, {}
    raw_groups, raw_starts, raw_ends = [], [], []
    row_free = col_free = cast_free = 0
    cast_ready = []
    for op in ops:
        a, b = op.coordinate
        start = op.words[0][2]
        channels = range(start, start + op.lanes)
        groups = [(a, x, start, op.lanes) for x in SUPPORT[b]]
        for key in groups:
            if key not in row_done:
                _, x, _, _ = key
                words = tuple((y, x, c) for y, c in product(SUPPORT[a], channels))
                ready = max(reads[word] for word in words) + 1
                begin = max(row_free, ready)
                row_free = begin + ceil_ratio(op.lanes, transform_rate)
                raw_groups.append(words)
                raw_starts.append(begin)
                raw_ends.append(row_free)
                row_done[key] = row_free
        col_free = max(col_free, *(row_done[key] for key in groups)) + ceil_ratio(op.lanes, transform_rate)
        for key in groups:
            row_last_use[key] = col_free
        cast_free = max(cast_free, col_free) + ceil_ratio(op.lanes, cast_rate)
        cast_ready.append(cast_free)
    intermediate_words = peak_lives(row_done, row_last_use, lambda key: key[-1])
    inputs = [RawWords(words) for words in raw_groups]
    raw = dict(prepare_starts=raw_starts, prepare_ends=raw_ends)
    return cast_ready, inputs, raw, intermediate_words


class RawWords:
    def __init__(self, words):
        self.words = words


def peak_lives(produced, retired, size):
    deltas = defaultdict(int)
    for key, stamp in produced.items():
        deltas[stamp] += size(key)
        deltas[retired[key]] -= size(key)
    live = peak = 0
    for stamp in sorted(deltas):
        live += deltas[stamp]
        assert live >= 0
        peak = max(peak, live)
    assert live == 0
    return peak


def schedule_outputs(sites, ops, returns, inverse_rate, downstream_ticks, output_lanes):
    plain = {}
    for packet, op in enumerate(ops):
        plain[op.coordinate] = returns[packet]
    uses = {(y, x): [(y, column) for column in range(4) if OUTPUT[x][column]]
            for y, x in sites}
    row_tasks = sorted((max(plain[row, column] for row in range(4) if OUTPUT[y][row]), (y, column))
                       for y, column in set().union(*uses.values()))
    first_done, inverse_t = {}, 0
    duration = ceil_ratio(2 * output_lanes, inverse_rate)
    for stamp, site in row_tasks:
        inverse_t = max(inverse_t, stamp) + duration
        first_done[site] = inverse_t
    col_tasks = sorted((max(first_done[key] for key in group), site) for site, group in uses.items())
    inverse_col = downstream = 0
    outputs, retired = {}, {}
    for stamp, site in col_tasks:
        inverse_col = max(inverse_col, stamp) + duration
        downstream = max(downstream, inverse_col) + downstream_ticks
        outputs[site] = downstream
        for key in uses[site]:
            retired[key] = inverse_col
    output_words = peak_lives(first_done, retired, lambda _: output_lanes)
    return outputs, output_words


def pipeline(sites, ops, ring, reads, stage_rate, cast_rate, issue_gap=1, matrix_latency=4,
             downstream_ticks=2, output_lanes=128):
    ready, raw, anchors, input_words = schedule_input(ops, reads, stage_rate, cast_rate)
    assert set(reads) == {u for op in raw for u in op.words}
    previous_issue = -issue_gap
    returns = []
    for stamp in ready:
        previous_issue = max(previous_issue + issue_gap, stamp)
        returns.append(previous_issue + matrix_latency)
    outputs, output_words = schedule_outputs(sites, ops, returns, stage_rate, downstream_ticks, output_lanes)
    return dict(last=max(outputs.values()), first=min(outputs.values()),
                latest_peak=retime_reads(raw, ring, anchors),
                staged_peak=retained(raw, reads, anchors["prepare_ends"]),
                input_scratch_32b=input_words, inverse_scratch_fp32=output_words)
