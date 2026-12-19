"""Match score centering, quotient accuracy, and the head-packing service menu."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from centered_attention_values import quality
from sana_linear_head_calendar import CONFIG, calendar, make_layouts, PROFILES, ROOT


ARCHIVE = ROOT / "reports" / "statistics" / "2026-12-20-sana-linear-heads" / "result.json"


def brief(row):
    return {key: row[key] for key in ("name", "groups", "finish", "service_by_resource", "preformatted",
                                    "observer", "restore", "summaries", "argument_bytes", "result_bytes", "bytes")}


def menu(heads, tokens, rates):
    layouts = make_layouts(heads)
    # Independent BF16 choices use the same physical resources. No dedicated
    # reduction hardware is granted to the fixed baseline.
    return [
        brief(calendar(layout, tokens, rates, False, preformatted=pref))
        for layout in (layouts[1], layouts[2], layouts[4])
        for pref in ((False, True) if layout != layouts[4] else (False,))
    ]


def hybrid(heads, tokens, rates, eligible, wide_reference):
    narrow = None
    wide = None
    if eligible:
        layout = make_layouts(eligible)[3]
        narrow = brief(calendar(layout, tokens, rates, False, preformatted=True, restore="explicit"))
    if eligible < heads:
        wide = min(menu(heads - eligible, tokens, rates), key=lambda row: row["finish"])
    phases = list(filter(None, (narrow, wide)))
    resources = {name for row in phases for name in row["service_by_resource"]}
    lower = max(sum(row["service_by_resource"].get(name, 0) for row in phases) for name in resources)
    serial = sum(row["finish"] for row in phases)
    return dict(eligible=eligible, sequential=serial, resource_floor=lower,
                relative_ticks=serial - wide_reference, narrow=narrow, wide=wide)


def run():
    config_bytes = CONFIG.read_bytes()
    config = json.loads(config_bytes)
    heads = config["num_attention_heads"]
    parent = json.loads(ARCHIVE.read_bytes())
    assert parent["config_sha256"] == sha256(config_bytes).hexdigest()
    native = json.loads(CONFIG.with_name("result.json").read_bytes())
    tokens = native["geometry"]["rows"]
    assert tokens == 1024 and heads == 36
    profiles = []
    layouts = make_layouts(heads)
    for rates in PROFILES:
        previous = next(p for p in parent["profiles"] if tuple(p["rates"]) == rates)
        baseline = min(menu(heads, tokens, rates), key=lambda row: row["finish"])
        assert baseline["finish"] == min(
            row["finish"] for row in previous["rows"] if row["k"] == 128 and not row["dedicated_denominator"]
        )
        scenarios = [
            brief(calendar(layouts[3], tokens, rates, False, preformatted=preformatted,
                           observer=observer, restore=restore))
            for preformatted, observer, restore in (
                (False, False, "explicit"),
                (True, False, "explicit"),
                (True, False, "fused"),
                (True, True, "explicit"),
            )
        ]
        scenarios.append(brief(calendar(layouts[3], tokens, rates, False, preformatted=True,
                                        observer=True, restore="fused", summaries=True)))
        conditional = [hybrid(heads, tokens, rates, count, baseline["finish"]) for count in (9, 18, 27, 36)]
        profiles.append(dict(rates=rates, baseline=baseline, scenarios=scenarios, hybrid=conditional))
    return dict(status="complete", source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                parent_sha256=sha256(ARCHIVE.read_bytes()).hexdigest(), profiles=profiles, quality=quality())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = run()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for profile in output["profiles"]:
        print(profile["rates"], profile["baseline"]["finish"], [r["finish"] for r in profile["scenarios"]])


if __name__ == "__main__":
    main()
