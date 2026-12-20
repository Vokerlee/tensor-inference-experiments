"""Price placing a dynamic attention center inside the next projection's bias."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES, Calendar
from residual_layer_placement import (
    ARGUMENT_CAPACITY, BANK_WORD, FP32_WORD, RHS_BLOCK, ceil_div, groups,
)
from sana_projection_bias_quality import quality


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "statistics"
PARENT = REPORTS / "2026-12-20-sana-centered-score" / "result.json"
GEOMETRY = ROOT / "models" / "sana-sprint-06b" / "geometry-2026-11-23.json"
ROW_CONTEXT = 128
RESULT_CAPACITY = 2 * 1024**2
TILES = (64, 96, 120, 128)
PLANS = ("baseline", "virtual_row", "spill_center", "prepass")


def make_tiles(rows, tile, plan):
    first = min(rows, tile - (plan == "virtual_row" and tile == ROW_CONTEXT))
    return [(0, first)] + [(lo + first, hi + first) for lo, hi in groups(rows - first, tile)]


class ProjectionReplay:
    """One matrix context; load a weight group once and reuse programmed K blocks."""

    def __init__(self, cal, rows, k_tiles, n_tiles, tile, plan):
        self.cal = cal
        self.rows = rows
        self.k_tiles = k_tiles
        self.n_tiles = n_tiles
        self.tile = tile
        self.plan = plan
        self.core = None
        self.group_last = None
        self.output_release = [None, None]
        self.turn = 0
        center_row = k_tiles * BANK_WORD if plan != "baseline" else 0
        self.group_width = min(n_tiles, (ARGUMENT_CAPACITY - (tile * k_tiles * BANK_WORD + center_row))
                               // (k_tiles * RHS_BLOCK))
        assert self.group_width >= 1
        self.argument_bytes = self.group_width * k_tiles * RHS_BLOCK + tile * k_tiles * BANK_WORD + center_row
        self.result_bytes = 2 * (tile * (FP32_WORD + BANK_WORD)) + (n_tiles * FP32_WORD if center_row else 0)
        assert self.argument_bytes <= ARGUMENT_CAPACITY and self.result_bytes <= RESULT_CAPACITY

    def program(self, weights, *deps):
        self.core = self.cal.add("matrix", RHS_BLOCK, "program", weights, self.core, *deps)

    def center_issue(self, center, *deps):
        self.core = self.cal.add("matrix", BANK_WORD, "center_issue", center, self.core, *deps, ticks=1)

    def bias(self):
        return self.cal.add("result", FP32_WORD, "bias_write", self.core)

    def group(self, pfirst, plast, center):
        weights = self.cal.add("dma", (plast - pfirst) * self.k_tiles * RHS_BLOCK, "rhs_dma", self.group_last)
        prepared = {}
        if self.plan == "prepass":
            for panel in range(pfirst, plast):
                for _ in range(self.k_tiles):
                    self.program(weights)
                    self.center_issue(center)
                prepared[panel] = self.bias()
                self.core = prepared[panel]

        previous_tile = self.group_last
        for first, last in make_tiles(self.rows, self.tile, self.plan):
            count = last - first
            lhs = self.cal.add("dma", count * self.k_tiles * BANK_WORD, "lhs_dma", previous_tile)
            for panel in range(pfirst, plast):
                slot = self.turn % 2
                extra = first == 0 and self.plan in ("virtual_row", "spill_center")
                if extra and self.plan == "virtual_row":
                    assert count + 1 <= ROW_CONTEXT
                partial = None
                for k in range(self.k_tiles):
                    self.program(weights, self.output_release[slot] if k == 0 else None)
                    if extra:
                        if self.plan == "spill_center" and partial is not None:
                            partial = self.cal.add("result", FP32_WORD, "bias_reload", partial, self.core)
                        self.center_issue(center, partial)
                        if self.plan == "spill_center":
                            if k + 1 < self.k_tiles:
                                partial = self.cal.add("result", FP32_WORD, "bias_spill", self.core)
                                self.core = partial
                            else:
                                prepared[panel] = self.bias()
                                self.core = prepared[panel]
                    self.core = self.cal.add("matrix", count * BANK_WORD, "data_issue", self.core, lhs, ticks=count)
                if extra and self.plan == "virtual_row":
                    prepared[panel] = self.bias()
                returned = self.cal.add("result", count * FP32_WORD, "return", self.core)
                self.core = self.cal.join(returned, prepared[panel] if extra and self.plan == "virtual_row" else None)
                bias = prepared.get(panel)
                if bias is not None:
                    bias = self.cal.add("result", FP32_WORD, "bias_read", bias)
                epilogue = self.cal.add("vector", 0, "biased_cast", returned, bias, ticks=count)
                out = self.cal.add("result", count * BANK_WORD, "output", epilogue)
                self.cal.add("vector", 0, "row_ready", out, ticks=0)
                self.output_release[slot] = out
                self.turn += 1
            previous_tile = self.core
        self.group_last = self.core

    def build(self):
        center = None
        if self.plan != "baseline":
            center = self.cal.add("dma", self.k_tiles * BANK_WORD, "center_input")
        for pfirst, plast in groups(self.n_tiles, self.group_width):
            self.group(pfirst, plast, center)
        assert self.cal.bytes["rhs_dma"] == self.k_tiles * self.n_tiles * RHS_BLOCK
        assert self.cal.bytes["data_issue"] == self.rows * self.k_tiles * self.n_tiles * BANK_WORD
        expected = 0 if self.plan == "baseline" else self.k_tiles * self.n_tiles * BANK_WORD
        assert self.cal.bytes["center_issue"] == expected


def run_projection(shape, rates, plan, tile):
    cal = Calendar(*rates)
    projection = ProjectionReplay(cal, shape["M"], ceil_div(shape["K"], 128), ceil_div(shape["N"], 128), tile, plan)
    projection.build()
    best = min((cal.simulate(p) for p in PRIORITIES), key=lambda row: (row["finish"], row["policy"]))
    return dict(plan=plan, tile=tile, args_bytes=projection.argument_bytes,
                result_bytes=projection.result_bytes, group_width=projection.group_width, bytes=dict(cal.bytes),
                **best)


def execute():
    payload = GEOMETRY.read_bytes()
    geometry = json.loads(payload)
    shape = next(row for row in geometry["matrix_shapes"] if row["name"] == "transformer_blocks.0.attn1.to_out.0")
    assert [shape[key] for key in ("M", "K", "N")] == [1024, 1152, 1152]
    parent_payload = PARENT.read_bytes()
    parent = json.loads(parent_payload)
    profiles = []
    for row in parent["profiles"]:
        rates = row["rates"]
        cases = [run_projection(shape, rates, plan, tile) for plan in PLANS for tile in TILES]
        best = {plan: min((item for item in cases if item["plan"] == plan), key=lambda x: x["finish"])
                for plan in PLANS}
        bf16 = row["baseline"]["finish"] + best["baseline"]["finish"]
        explicit = next(item for item in row["scenarios"] if item["preformatted"]
                        and item["restore"] == "explicit" and not item["observer"])["finish"]
        ideal_fused = next(item for item in row["scenarios"] if item["preformatted"]
                           and item["restore"] == "fused" and not item["observer"])["finish"]
        guarded = row["scenarios"][-1]["finish"]
        folded = min(best[plan]["finish"] for plan in PLANS if plan != "baseline")
        profiles.append(dict(rates=rates, cases=cases, best=best,
                             end_to_end=dict(bf16=bf16, explicit_fp8=explicit + best["baseline"]["finish"],
                                             preapproved_folded=ideal_fused + folded,
                                             guarded_folded=guarded + folded)))
    return dict(status="complete", shape={k: shape[k] for k in ("name", "M", "K", "N")},
                geometry_sha256=sha256(payload).hexdigest(),
                parent_sha256=sha256(parent_payload).hexdigest(), profiles=profiles, quality=quality())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = execute()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for profile in result["profiles"]:
        print(profile["rates"], profile["end_to_end"])


if __name__ == "__main__":
    main()
