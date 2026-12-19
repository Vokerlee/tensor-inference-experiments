"""Price a shared V prefetch against independently prefetched static routes."""

import json

from compare_attention_protected_path import TIMING, archive, plans
from compare_attention_joint_decision import solve


def select_cases():
    grouped = archive("attention-common-path-guard")["cases"]
    originals = archive("attention-joint-packets")["high_resolution"]

    def key(row):
        return tuple(row["head"]), tuple(row["pair"]), row["k"], row["ticks"]

    source = {key(row): row for row in originals}
    for number in (12, 21):
        case = grouped[number]
        restricted = source[key(case)]["restricted"]
        paths = [[], []]
        for kind, row, *ids in restricted["actions"]:
            if kind == "P":
                paths[row].append(tuple(restricted["catalog"][ids[0]]))
        certified = plans(case, restricted)
        narrow = min((entry for entry in certified if entry["rate"] == 16), key=lambda row: row["nominal"])
        path = tuple(map(tuple, narrow["path"]))
        assert narrow["nominal"] == 804
        yield number, (path, path), tuple(map(tuple, paths)), case["ticks"]


def test(fast, fallback, ticks, *, cap, ingress, lead):
    residents = {None}
    if lead is not None:
        residents.update(path[0] for path in (*fast, *fallback))

    def priced(panel, deadline=None):
        occupied = max(0, TIMING["panel_ticks"] - lead) if panel is not None else 0
        return solve(fast, fallback, ticks, cap, ingress=ingress,
                     resident=panel, prepared=occupied, fallback_deadline=deadline)

    fixed = {panel: priced(panel) for panel in residents}
    fallbacks = [r["fallback"][0] for r in fixed.values() if r["fallback"] is not None]
    candidates = [r["candidate"][0] for r in fixed.values() if r["candidate"] is not None]
    ceiling = min(fallbacks, default=None)
    cheapest_final = min(candidates, default=None)
    priced_joint = [] if ceiling is None else [
        dict(resident=panel, result=(result if result["fallback"] is None or result["fallback"][0] == ceiling
                                    else priced(panel, ceiling)))
        for panel, result in fixed.items()
    ]
    options = [row for row in priced_joint if row["result"]["protected"] is not None]
    best = min(options, key=lambda x: x["result"]["protected"][0][0], default=None)
    return dict(cap=cap, ingress=ingress, lead=lead, fixed=ceiling, known=cheapest_final, joint=best,
                states=[dict(resident=panel, result=result) for panel, result in fixed.items()])


def main():
    profiles = [
        dict(cap=4096, ingress=128, lead=None),
        dict(cap=4096, ingress=128, lead=96),
        dict(cap=4096, ingress=128, lead=97),
        dict(cap=4096, ingress=128, lead=128),
        dict(cap=4096, ingress=24, lead=None),
        dict(cap=4352, ingress=128, lead=None),
    ]
    result = []
    for case, fast, slow, ticks in select_cases():
        rows = [test(fast, slow, ticks, **profile) for profile in profiles]
        assert rows[0]["fixed"] is None and rows[1]["fixed"] is None
        assert rows[2]["fixed"] is not None and rows[3]["fixed"] is not None
        if case == 12:
            assert rows[2]["joint"] is None and rows[3]["joint"] is None
        else:
            assert rows[2]["joint"] is not None and rows[3]["joint"] is not None
        result.append(dict(case=case, rows=rows))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
