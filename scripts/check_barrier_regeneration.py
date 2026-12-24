"""Verify regeneration schedules at whole-vector normalization barriers."""

import argparse
import gzip
import hashlib
import json
from itertools import combinations
from pathlib import Path


TRACE = Path(
    "reports/statistics/2026-12-01-decoder-source-consumers/"
    "sdxl-source-consumers-options-20261201.json.gz"
)


def trace_contract():
    """Bind the abstract stencil and shortcuts to observed storage edges."""
    archive = TRACE.read_bytes()
    trace = json.loads(gzip.decompress(archive))
    events = {event["id"]: event for event in trace["events"]}
    assert trace["latent_shape"] == [1, 4, 128, 128]
    side = 1024
    channels = 128
    source = events[142]["outputs"][0]
    state = source["storage"]
    shortcut = None
    stages = []
    for layer, (norm, conv) in enumerate(
        [(143, 145), (146, 149), (152, 154), (155, 158), (161, 163)], 1
    ):
        if layer % 2:
            shortcut = state
        group = events[norm]
        assert group["operation"] == "aten.group_norm.default"
        assert group["operator_options"]["num_groups"] == 32
        assert group["inputs"][0]["shape"] == [1, channels, side, side]
        add = None
        for index in range(norm, conv + 1):
            event = events[index]
            assert event["inputs"][0]["storage"] == state
            if index == norm + 1:
                assert event["operation"] == "aten.silu.default"
            if norm + 1 < index < conv:
                assert event["operation"] == "aten.dropout.default"
                assert event["operator_options"]["train"] is False
            state = event["outputs"][0]["storage"]
        assert event["operation"] == "aten.conv2d.default"
        assert event["operator_options"]["stride"] == [1, 1]
        assert event["operator_options"]["padding"] == [1, 1]
        out = channels if layer < 5 else 3
        assert event["inputs"][1]["shape"] == [out, channels, 3, 3]
        assert event["outputs"][0]["shape"] == [1, out, side, side]
        if layer % 2 == 0:
            add = events[conv + 1]
            assert add["operation"] == "aten.add.Tensor"
            assert {a["storage"] for a in add["inputs"]} == {shortcut, state}
            event = events[conv + 2]
            assert event["operation"] == "aten.div.Tensor"
            assert event["inputs"][0]["storage"] == add["outputs"][0]["storage"]
            state = event["outputs"][0]["storage"]
        assert event["outputs"][0]["dtype"] == "torch.bfloat16"
        stages.append({"norm": norm, "conv": conv, "output": state,
                       "skip": shortcut if add else None})
    assert source["dtype"] == "torch.bfloat16"
    return {
        "trace": str(TRACE),
        "sha256": hashlib.sha256(archive).hexdigest(),
        "latent_shape": trace["latent_shape"],
        "source": source["storage"],
        "source_bytes": source["logical_bytes"],
        "stages": stages,
    }


class Grid:
    """One bit per spatial position, with clipped rather than circular halos."""

    def __init__(self, side):
        self.side = side
        self.sites = side**2
        self.full = (1 << self.sites) - 1
        left = self.full // ((1 << side) - 1)
        self.can_left = self.full ^ left
        self.can_right = self.full ^ (left << (side - 1))

    def neighborhood(self, mask):
        row = mask | ((mask & self.can_left) >> 1) | ((mask & self.can_right) << 1)
        return (row | (row >> self.side) | (row << self.side)) & self.full

    def square(self, length):
        return sum(((1 << length) - 1) << (j * self.side) for j in range(length))

    def requests(self, stored, residual):
        """Trace dependencies backwards from this round's required output."""
        last = len(stored)
        demand = [0] * last + [self.full]
        for layer in range(last, 0, -1):
            active = demand[layer]
            demand[layer - 1] |= self.neighborhood(active)
            if residual and layer % 2 == 0:
                demand[layer - 2] |= active
            demand[layer - 1] &= ~stored[layer - 1]
        return [bits.bit_count() for bits in demand]


def keep_at(last, residual):
    """The source is available from the preceding pass over layer zero."""
    if last == 2:
        return 1
    if residual and last % 2 == 0:
        return last - 2
    return last - 1


def placement(grid, length, last, layer):
    kept = [0] * last
    kept[layer] = grid.square(length)
    return kept


def check_small():
    """Allow every subset of sites at every depth, including the source."""
    grid = Grid(4)
    for site in range(grid.sites):
        row, col = divmod(site, grid.side)
        expected = sum(1 << (i * 4 + j) for i in range(4) for j in range(4)
                       if max(abs(i - row), abs(j - col)) <= 1)
        assert grid.neighborhood(1 << site) == expected

    checks = []
    for last in range(1, 6):
        optima = {kind: [10**9, 10**9] for kind in (False, True)}
        trials = 0
        # Fewer entries cannot help. Enumerate every set of four.
        for addresses in combinations(range(last * grid.sites), 4):
            stored = [0] * last
            for addr in addresses:
                depth, site = divmod(addr, grid.sites)
                stored[depth] |= 1 << site
            trials += 1
            for residual, opt in optima.items():
                reads, *work = grid.requests(stored, residual)
                cost = sum(work)
                opt[0] = min(opt[0], cost)
                opt[1] = min(opt[1], cost + reads)
        for residual, opt in optima.items():
            kept = placement(grid, 2, last, keep_at(last, residual))
            reads, *work = grid.requests(kept, residual)
            assert [sum(work), sum(work) + reads] == opt
            checks.append({"last": last, "residual": residual,
                           "placements": trials, "min_work": opt[0],
                           "min_work_plus_source": opt[1]})
    return checks


def schedule(grid, length, residual, latest=False):
    """Count regenerated vectors by layer, including the constant final readout."""
    rounds = []
    for last in range(1, 6):
        kept = last - 1 if latest else keep_at(last, residual)
        stored = placement(grid, length, last, kept)
        counts = grid.requests(stored, residual)
        if not latest:
            for depth, actual in enumerate(counts):
                skipped = max(0, length - (kept - depth))**2 if depth <= kept else 0
                if residual and last == 2 and depth == 0:
                    skipped = 0
                assert actual == grid.sites - skipped
        rounds.append({"retained_layer": kept, "source": counts[0],
                       "conv_sites": counts[1:]})
    dense = sum(sum(data["conv_sites"][:4]) for data in rounds)
    reads = sum(data["source"] for data in rounds)
    return {
        "intermediate_sites": dense,
        "intermediate_mac_slots": dense * 128 * 128 * 9,
        "extra_intermediate_sites": dense - 4 * grid.sites,
        "final_sites": grid.sites,
        "source_reads": reads,
        "source_bytes": reads * 256,
        "rounds": rounds,
    }


def compact_candidate(grid, length):
    """Grant an exact half-width record to layer three at the fourth pass."""
    full = placement(grid, length, 4, 2)
    thin = [0, 0, 0, (1 << (2 * length**2)) - 1]
    direct = grid.requests(full, True)
    packed = grid.requests(thin, True)
    saved = sum(direct[1:]) - sum(packed[1:])
    extra = packed[0] - direct[0]
    assert saved == 2 * length - 1
    assert extra == (length - 2)**2
    return {"raw": direct, "half_width": packed,
            "saved_sites": saved, "extra_source_reads": extra}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grid = Grid(1024)
    side = 512
    report = {
        "input": trace_contract(),
        "checkpoint_bytes": side**2 * 256,
        "residual": schedule(grid, side, True),
        "latest_only": schedule(grid, side, True, latest=True),
        "without_shortcuts": schedule(grid, side, False),
        "conditional_width": compact_candidate(grid, side),
        "exhaustive": check_small(),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
