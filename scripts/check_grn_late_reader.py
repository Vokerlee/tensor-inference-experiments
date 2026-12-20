"""Compare GRN endpoint protection when result-port traffic outlives the first output."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from grn_aligned_tail import ARCHIVE, LINE, rounded
from grn_guarded_port_window import (
    AGGRESSIVE, ARENA, COMPACT, FORMATS, PICKS, RAW, ROOT, CarryIn, endpoint_followup,
)
from grn_shared_producer_service import HEAD_BYTES
from result_port_burst_contract import exclude


PRIOR = ROOT / "reports/statistics/2026-12-20-grn-guarded-port-window/endpoint-window.json.gz"
ENDS = ("first_full", "finish")


class LateService(CarryIn):
    def __init__(self, packets, plan, switch, busy, guard, windows, reader):
        super().__init__(packets, plan, switch, busy, guard)
        self.windows = windows
        self.reader = reader
        # A late exact reader prevents compact encoding in the old
        # address. Use the existing separately reserved record case.
        self.copied = reader is not None

    def transfer(self, tick, amount, action, row):
        if not amount:
            return tick
        lines = rounded(amount) // LINE
        start, _ = exclude(max(tick, self.port_ready), lines, self.windows, 0)
        end = start + lines
        self.port_ready = end
        self.transfers.append((start, end, lines, action, row))
        return end

    def additional_ranges(self):
        if self.reader is None or self.tick >= self.reader[1] or not self.seen:
            return {}
        # The producer's original BF16 head already counts until it
        # is replaced or released by the main final contraction.
        if self.mode[0] == RAW[1] and self.head[0] == HEAD_BYTES:
            return {}
        return {"late_original_head": HEAD_BYTES}

    def execute(self):
        outcome = super().execute()
        spans = sorted([*self.windows, *((a, b) for a, b, _, _, _ in self.transfers)])
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
        if self.reader is not None:
            assert self.reader in self.windows
            assert self.reader[0] >= outcome["last_source_tick"]
            assert self.reader[1] - self.reader[0] == HEAD_BYTES // LINE
            assert outcome["first_full"] <= self.reader[0] and self.reader[1] < outcome["finish"]
        return dict(**outcome, decision=self.decision, trace=self.transfers)


def measure(block, recipe, switch, busy, guard, windows=(), reader=None):
    plan = () if recipe == "raw" else (recipe,)
    packets = [block["records"][0]["choices"][recipe]] if plan else []
    packets.extend([RAW] * (len(PICKS) - len(packets)))
    return LateService(packets, plan, switch, busy, guard, windows, reader).execute()


def report(result):
    fields = (*ENDS, "decision", "physical_peak", "committed", "port_lines", "peak_detail", "first_attempt")
    return {key: result[key] for key in fields}


def compare(block, before):
    # Reproduce original results and preserve the original early
    # carry-in for every additional-service fixture.
    assert endpoint_followup(block) == before
    rows = []
    for switch in (0, 8):
        busy = 23
        base = measure(block, "raw", switch, busy, "overlap")
        favorable = measure(block, COMPACT, switch, busy, "shadow")
        lead = base["first_full"] - favorable["first_full"]
        original_suffix = [a for a in base["trace"] if a[0] >= base["first_full"]]
        assert lead == 14 and len(original_suffix) > 2
        # The external reservation may begin when only the candidate
        # has produced row zero, or at the first, central or final
        # port operation after both row-zero results.
        windows = [("gap", favorable["first_full"] + 1, 2 * lead)]
        for label, item in zip(("first", "middle", "last"),
                               (original_suffix[0], original_suffix[len(original_suffix) // 2], original_suffix[-1]),
                               strict=True):
            tick = max(base["first_full"], item[0] - 1)
            windows.append((label, tick, 2 * lead))
        # The independent exact reader accesses the original 512 B
        # head after both main paths would have finished row zero.
        read_tick = base["first_full"] + 2 * lead
        raw_reader = (read_tick, read_tick + HEAD_BYTES // LINE)
        fixtures = [(label, ((t, t + length),), None) for label, t, length in windows]
        fixtures += [("control", (), None), ("exact-reader", (raw_reader,), raw_reader)]
        for label, reservation, reader in fixtures:
            raw = measure(block, "raw", switch, busy, "overlap", reservation, reader)
            attempts = {recipe: measure(block, recipe, switch, busy, "shadow", reservation, reader)
                        for recipe in (COMPACT, AGGRESSIVE)}
            # Use every original static recipe with the same early
            # guard and the same new port and ownership constraints.
            static = [("raw", raw), *((recipe, measure(block, recipe, switch, busy, "overlap",
                                                     reservation, reader)) for recipe in (*FORMATS, "all"))]
            for cap in (ARENA, ARENA + HEAD_BYTES) if reader else (ARENA,):
                eligible = [(recipe, r) for recipe, r in static if r["physical_peak"] <= cap
                            and all(r[k] <= raw[k] for k in ENDS)]
                best_name, best = min(eligible, key=lambda x: (x[1]["finish"], x[1]["first_full"],
                                                               x[1]["physical_peak"], x[0]))
                results = {}
                for recipe, r in attempts.items():
                    delta = {k: r[k] - raw[k] for k in ENDS}
                    results[recipe] = dict(metrics=report(r), delta=delta,
                                           fits=r["physical_peak"] <= cap, meets=max(delta.values()) <= 0)
                outcomes = tuple(results.values())
                rows.append(dict(switch=switch, kind=label, windows=reservation, reader=reader,
                                 cap=cap, raw=report(raw), static=best_name, static_metrics=report(best),
                                 outcomes=results, safe_observed=all(r["fits"] and r["meets"] for r in outcomes)))
    return dict(block=block["block"], rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior, archive = ((p.read_bytes(), p.parent.name) for p in (PRIOR, ARCHIVE))
    earlier = json.loads(gzip.decompress(prior[0]))
    blocks = json.loads(gzip.decompress(archive[0]))["blocks"]
    rows = [compare(a, b) for a, b in zip(blocks, earlier, strict=True)]
    print([(a["block"], sum(r["safe_observed"] for r in a["rows"]), len(a["rows"])) for a in rows], flush=True)
    payload = dict(rows=rows, archives={name: sha256(data).hexdigest() for data, name in (prior, archive)})
    args.output.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
