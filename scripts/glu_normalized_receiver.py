"""Price the SANA post-projection join and the next row-statistics barrier."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import round_bf16
from glu_halo_port_calendar import BEAT, OUTPUT_PANELS, materialized_reference, pair, simulate
from glu_residency import build_trace, simulate as simulate_cache
from sana_residual_bank_last_read import panel_arrays


LANES = 128
EPS = np.float32(1e-6)
ARCHIVE = Path("reports/statistics/2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202")
SDXL = Path("reports/statistics/2026-12-20-sdxl-groupnorm-k-dependency/result.json")


class Receiver:
    def __init__(self, cal, base, rows, policy, *, materialized=False):
        self.cal = cal
        self.base = base
        self.held = {}
        self.expected = {}
        self.policy = policy
        self.materialized = materialized
        if materialized and policy in ("row", "first"):
            raise ValueError("the reused single-panel result buffer needs immediate epilogues")
        # A skip/restore line, a normalized outbound line, nine gate lines,
        # and optionally two FP32 statistics per in-flight row.
        self.lines = 2 + OUTPUT_PANELS + ((8 * rows + BEAT - 1) // BEAT if policy == "fused" else 0)
        self.time = 0
        for panel in range(OUTPUT_PANELS):
            self.time = cal.xfer("arg", (base + 2 + panel,), self.time + 2, "resident_gate_write")
        cal.drain(self.time)
        self.first = None
        self.first_residual = None
        self.stripe_first = []
        self.local_first = None

    def line(self, row):
        return self.base + 2 + OUTPUT_PANELS + row // (BEAT // 8)

    def transfer_skip(self, time):
        time += 2  # 256-byte backing read at the matched 128 B/tick DMA rate.
        time = self.cal.xfer("arg", (self.base,), time, "skip_stage_write")
        return self.cal.xfer("arg", (self.base,), time, "skip_stage_read")

    def join(self, row, panel, address, ready):
        assert self.expected.get(row, 0) == panel
        self.expected[row] = panel + 1
        self.held.setdefault(row, []).append(address)
        time = self.cal.xfer("res", pair(address), max(self.time, ready), "residual_projection_read")
        time = self.transfer_skip(time)
        time += 2  # Fixed BF16 gate-product and addition steps.
        time = self.cal.xfer("res", (address,), time, "residual_write")
        if self.first_residual is None:
            self.first_residual = time
        if self.policy == "fused":
            stat = self.line(row)
            if panel:
                time = self.cal.xfer("arg", (stat,), time, "statistics_read")
            time += 1
            if panel < OUTPUT_PANELS - 1:
                time = self.cal.xfer("arg", (stat,), time, "statistics_write")
        if self.materialized:
            time = self.cal.xfer("res", (address,), time, "residual_backing_read") + 2
        self.time = time
        if panel == OUTPUT_PANELS - 1:
            self.finish(row)
        return self.time

    def residual_panel(self, address, time):
        if self.materialized:
            time += 2
            time = self.cal.xfer("arg", (self.base,), time, "residual_restore_write")
            return self.cal.xfer("arg", (self.base,), time, "residual_restore_read")
        return self.cal.xfer("res", (address,), time, "normalization_read")

    def finish(self, row):
        assert self.expected.pop(row) == OUTPUT_PANELS
        panels = self.held.pop(row)
        time = self.time
        if self.policy != "fused":
            for address in panels:
                time = self.residual_panel(address, time) + 1
        time += 2  # Once the complete declared statistics are available.
        first_panel = None
        for address in panels:
            time = self.residual_panel(address, time) + 1
            time = self.cal.xfer("arg", (self.base + 1,), time, "normalized_publish")
            if first_panel is None:
                first_panel = time
            # Residual skip remains required by the next block. On a
            # stripe-local plan, store the BF16 read to backing before
            # reusing this RES arena. No second RES read is granted.
            if not self.materialized:
                time += 2
                self.cal.work["residual_backing_fanout"] += 1
        self.time = time
        if self.first is None:
            self.first = time
            self.first_panel = first_panel
        if self.local_first is None:
            self.local_first = time

    def arrive(self, row, panel, address, ready):
        if self.policy in ("panel", "fused"):
            return self.join(row, panel, address, ready)
        self.held.setdefault(row, []).append(address)
        assert len(self.held[row]) == panel + 1
        if self.policy == "first" and row == 0 and panel == OUTPUT_PANELS - 1:
            panels = self.held.pop(row)
            for index, src in enumerate(panels):
                self.join(row, index, src, ready)
            return self.time
        return None

    def drain(self, time, rows):
        self.time = max(time, self.time)
        if self.policy in ("row", "first"):
            pending, self.held = self.held, {}
            assert len(pending) == rows - int(self.policy == "first")
            for row, panels in sorted(pending.items()):
                for panel, address in enumerate(panels):
                    self.join(row, panel, address, self.time)
        assert not self.held and not self.expected
        self.stripe_first.append(self.local_first)
        self.local_first = None
        return self.time

    def metrics(self):
        return dict(first_residual=self.first_residual, first_normalized_panel=self.first_panel,
                    local_first_normalized_row=self.stripe_first, extra_arg_bytes=self.lines * BEAT)


def stats(panel):
    return np.sum(panel, axis=-1, dtype=np.float32), np.sum(panel * panel, axis=-1, dtype=np.float32)


def finish(values, sums, squares):
    length = np.float32(OUTPUT_PANELS * LANES)
    mean = sums / length
    variance = np.maximum(squares / length - mean * mean, np.float32(0))
    scale = np.float32(1) / np.sqrt(variance + EPS)
    return round_bf16((values - mean[:, None, None]) * scale[:, None, None])


def audit_values():
    path = ARCHIVE / "report.json.gz"
    report = json.loads(gzip.decompress(path.read_bytes()))
    picks = [0, 7, 14, 21, 28, 35, 42, 49]
    counts = dict(calls=len(picks), rows=0, values=0, illegal_prefix_changes=0)
    for index in picks:
        skip, projection, gate = panel_arrays(ARCHIVE, report["calls"][index])
        residual = round_bf16(skip + round_bf16(projection * gate))
        row_sums, row_squares = stats(residual)
        sums = np.zeros(len(residual), dtype=np.float32)
        squares = np.zeros_like(sums)
        for group in range(OUTPUT_PANELS):
            # Early calculation consumes the same panels in the same order.
            new = round_bf16(skip[:, group] + round_bf16(projection[:, group] * gate[group]))
            assert new.tobytes() == residual[:, group].tobytes()
            a, b = stats(new)
            sums += a
            squares += b
        expected = finish(residual, np.add.accumulate(row_sums, axis=1)[:, -1],
                          np.add.accumulate(row_squares, axis=1)[:, -1])
        actual = finish(residual, sums, squares)
        assert actual.tobytes() == expected.tobytes()
        unchanged_prefix = residual[:, 0].copy()
        alternate = residual.copy()
        alternate[:, -1] = round_bf16(alternate[:, -1] + np.float32(4))
        a, b = stats(alternate)
        alternate_out = finish(alternate, np.add.accumulate(a, axis=1)[:, -1],
                               np.add.accumulate(b, axis=1)[:, -1])
        assert alternate[:, 0].tobytes() == unchanged_prefix.tobytes()
        counts["illegal_prefix_changes"] += int(np.any(alternate_out[:, 0] != expected[:, 0], axis=1).sum())
        counts["rows"] += len(residual)
        counts["values"] += actual.size
    assert counts["illegal_prefix_changes"] == counts["rows"]
    return dict(**counts, manifest_sha256=sha256(path.read_bytes()).hexdigest())


def independent_group_support():
    source = SDXL.read_bytes()
    trace = json.loads(source)["cases"]
    outcomes = []
    for case in trace:
        # Change only a late spatial position of one group. An identical
        # first local row has a different group-normalized first value.
        # Evaluate constant-size sufficient statistics for this witness.
        count = case["rows"] * case["channels"] // case["groups"]
        def first_value(late):
            mean = (1 + late) / count
            variance = (1 + late * late) / count - mean * mean
            return (1 - mean) / (variance + float(EPS))**0.5
        assert first_value(0) != first_value(4)
        # A producer panel here spans all spatial positions of its channels.
        groups_per_page = 128 * case["groups"] // case["channels"]
        for contract in case["contracts"]:
            support = [set(panel["group_ids"]) for panel in contract["panels"]]
            available = set(range(groups_per_page))
            end = next((i for i, groups in enumerate(support) if not groups <= available), len(support))
            assert end == contract["issuable_prefix_by_producer_panels"][0]
            outcomes.append(dict(channels=case["channels"], spatial_rows=case["rows"], order=contract["order"],
                                 before_any_full_spatial_group=0, after_first_full_producer_panel=end))
    return dict(source_sha256=sha256(source).hexdigest(), cases=outcomes)


def run(args):
    with gzip.open(args.parent, "rt") as stream:
        parent = json.load(stream)["cases"][0]
    cases = {}
    for mode in ("recompute", "direct"):
        cases[mode] = {}
        for policy in ("row", "first", "panel", "fused"):
            def make(cal, base, rows, **kwargs):
                return Receiver(cal, base, rows, policy, **kwargs)

            outcome = simulate(mode, args.arg_banks, args.res_banks, 0, make)
            counts = outcome["counters"]
            template = parent["best"]["recomputed" if mode == "recompute" else "any_retained"]["general"]
            assert counts["issues"] == template["vectors"]
            assert (counts["rhs_write"] + counts["source_write"]) * BEAT == template["general"]
            for key, factor in (("residual_projection_read", 2), ("residual_write", 1),
                                ("normalized_publish", 1), ("residual_backing_fanout", 1)):
                assert counts[key] == 1024 * OUTPUT_PANELS * factor
            cases[mode][policy] = outcome
    cases["materialized"] = {}
    cache = build_trace(1024, 32, bits=16)
    for policy in ("panel", "fused"):
        def make(cal, base, rows, **kwargs):
            return Receiver(cal, base, rows, policy, **kwargs)

        epilogue_lines = 2 + OUTPUT_PANELS + (32 if policy == "fused" else 0)
        cache_lines = cache.cache_lines - epilogue_lines
        traffic = [simulate_cache(cache, name, cache_lines) for name in ("mru", "future_distance")]
        priced = min(traffic, key=lambda x: x["general_read_bytes"] + x["general_write_bytes"])
        cache_bytes = priced["general_read_bytes"] + priced["general_write_bytes"]
        outcome = materialized_reference(args.arg_banks, args.res_banks, parent, make, cache_bytes)
        assert outcome["counters"]["normalized_publish"] == 1024 * OUTPUT_PANELS
        assert outcome["extra_arg_bytes"] == epilogue_lines * BEAT
        outcome.update(cache_capacity_lines=cache_lines, cache_policy=priced["policy"], cache_bytes=cache_bytes)
        cases["materialized"][policy] = outcome
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--arg-banks", type=int, required=True)
    parser.add_argument("--res-banks", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(dict(arg=args.arg_banks, res=args.res_banks, cases=run(args),
                                          values=audit_values(), group_support=independent_group_support()),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
