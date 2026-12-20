"""Test whether shared-DMA observation changes pre-fence SDXL placement."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from sdxl_groupnorm_prefix_window import DEPENDENCY, ROOT, SOURCE_CHANNELS, replay


ARCHIVE = ROOT / "reports/statistics/2026-12-20-sdxl-groupnorm-prefix-window/result.json"
TRAFFIC = 512 * 1024
WORLDS = (("quiet", 0), ("entry", TRAFFIC), ("before_last_producer", TRAFFIC),
          ("after_stats", TRAFFIC))


def signature(row):
    return row["prepared"], tuple(row["admissions"]), tuple(row["spilled"]), row["shortcut_before"],         row["early_shortcut"], row["compact"]


def run(contract, dma, tails, template, **kwargs):
    prepared, admissions, spilled, before, early, compact = template
    return replay(contract, dma, tails, admissions, spilled, prepared, before, early, compact, **kwargs)


def evaluate(contract, previous):
    dma, tails = previous["dma"], previous["tails"]
    by_signature = {signature(row): row for row in previous["calendars"]}
    menu = tuple(sorted(set(by_signature) | {
        (2, (0,), (False,), before, False, True) for before in (False, True)
    }))
    entry = {}
    forked = {}

    for name, traffic in WORLDS:
        probe = dict(arrival=name, bytes=traffic, fork=False, observation_ticks=0)
        rows = [run(contract, dma, tails, template, probe=probe) for template in menu]
        if name == "quiet":
            for template, row in zip(menu, rows, strict=True):
                if template in by_signature:
                    assert row["completions_sha256"] == by_signature[template]["completions_sha256"]

        entry[name] = rows
        probe["fork"] = True
        probe["observation_ticks"] = 16
        variants = ((2, (0,), (False,), False, False, True),
                    (2, (0, tails - 1), (False, False), False, False, True))
        branches = [run(contract, dma, tails, template, probe=probe, priorities=("fifo",))
                    for template in variants]
        assert len({row["events"]["guard_prefix_sha256"] for row in branches}) == 1
        assert len({row["events"]["observed_dma_ticks"] for row in branches}) == 1
        forked[name] = branches

    # Later arrivals are hidden at entry. Distinguish only a descriptor
    # already queued at entry, and apply the quiet branch otherwise.
    quiet = min(range(len(menu)), key=lambda i: entry["quiet"][i]["finish"])
    entry_busy = min(range(len(menu)), key=lambda i: entry["entry"][i]["finish"])
    values = {}
    for name, _ in WORLDS:
        rows = entry[name]
        picked = entry_busy if name == "entry" else quiet
        oracle = min(range(len(rows)), key=lambda i: rows[i]["finish"])
        branches = forked[name]
        values[name] = dict(oracle=oracle, entry_choice=picked, entry_time=rows[picked]["finish"],
                            oracle_time=rows[oracle]["finish"],
                            fork_options=[row["finish"] for row in branches])
    fixed = min(range(len(menu)),
                key=lambda i: (max(rows[i]["finish"] for rows in entry.values()),
                               sum(rows[i]["finish"] for rows in entry.values())))
    early_classes = ("quiet", "before_last_producer", "after_stats")
    assert len({forked[name][0]["events"]["guard_prefix_sha256"] for name in
                ("quiet", "after_stats")}) == 1
    best_hidden = min(range(len(menu)),
                      key=lambda i: (max(entry[name][i]["finish"] - values[name]["oracle_time"]
                                         for name in early_classes),
                                     sum(entry[name][i]["finish"] for name in early_classes)))
    best_fork = min(range(2), key=lambda i: sum(rows[i]["finish"] for rows in forked.values()))
    fork_choice = {bool(forked[name][0]["events"]["observed_dma_ticks"]):
                   min(range(2), key=lambda i: forked[name][i]["finish"])
                   for name in ("quiet", "before_last_producer")}
    for name, rows in forked.items():
        seen = rows[0]["events"]["observed_dma_ticks"]
        choice = fork_choice.get(bool(seen), best_fork)
        values[name].update(guard_visible=seen, guard_choice=choice, guard_finish=rows[choice]["finish"])
    print(tails, dma, "fixed", menu[fixed], "oracle",
          [(name, menu[v["oracle"]], v["oracle_time"], v["entry_time"], v["fork_options"], v["guard_visible"], v["guard_finish"])
           for name, v in values.items()], flush=True)
    return dict(dma=dma, tails=tails, menu=menu, static=fixed, hidden=best_hidden, fixed_fork=best_fork,
                values=values, entry=entry, forked=forked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dma", type=int, required=True, choices=(32, 128))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = ARCHIVE.read_bytes()
    source = DEPENDENCY.read_bytes()
    cut, = (c for c in json.loads(source)["cases"] if c["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    results = [evaluate(contract, case) for case in json.loads(prior)["results"] if case["dma"] == args.dma]
    args.output.write_text(json.dumps(dict(parent=sha256(prior).hexdigest(),
                                           dependency=sha256(source).hexdigest(), results=results),
                                      separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
