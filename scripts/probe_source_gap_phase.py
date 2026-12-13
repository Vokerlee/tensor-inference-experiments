"""Preserve every old source reduction and the frozen phase-boundary programmes."""

import argparse
import csv
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import subprocess
import zipfile

from source_gap_phase import classify
from word_interval_envelopes import SourceFormat, covering, power

ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    "cofinal": ("2026-12-13-cofinal-quantizer-sources", "8cbac5b88ef5c1a97f57afe109ba954e5d69477ab65be8a8f43bb51fc21c1f5e"),
    "word": ("2026-12-13-word-interval-envelopes", "9c7eb0f517102e63c5e8b5527af45227928e0c9ada5bc49d6521fb45d337dc72"),
}
FILES = ("scripts/source_gap_phase.py", "scripts/probe_source_gap_phase.py", "scripts/audit_source_gap_phase.py",
         "tests/test_source_gap_phase.py", ".github/workflows/source-gap-phase.yml",
         "scripts/cofinal_quantizer_sources.py", "scripts/word_interval_envelopes.py", "scripts/research_log_capsule.py")


def save(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def integer(value):
    assert value.denominator == 1
    return value.numerator


def read_parent(slug, digest):
    folder = ROOT / "reports/statistics" / slug
    manifest = json.loads((folder / "manifest.json").read_text())
    data = (folder / "evidence.zip").read_bytes()
    assert sha256(data).hexdigest() == digest == manifest["capsule"]["sha256"]
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    assert set(members) == set(manifest["capsule_members"])
    for name, metadata in manifest["capsule_members"].items():
        assert metadata == dict(bytes=len(members[name]), sha256=sha256(members[name]).hexdigest())
    binding = dict(source=manifest["source_revision"], run=manifest["run_id"], capsule=manifest["capsule"],
                   files={name: dict(path=str((folder / name).relative_to(ROOT)), bytes=(folder / name).stat().st_size,
                                    sha256=sha256((folder / name).read_bytes()).hexdigest()) for name in ("evidence.zip", "manifest.json")})
    return binding, members


def source(domain):
    return SourceFormat(domain["precision"], domain["minimum"], domain["maximum"])


def rank(value, domain):
    units = integer(value / domain.quantum)
    assert units >= 0 and domain.contains(value)
    exponent = max(0, units.bit_length() - domain.precision + 1)
    return units if not exponent else (exponent << (domain.precision - 1)) + (units >> (exponent - 1)) - (1 << (domain.precision - 1))


def encode(values, domain, bound, tolerance):
    values = tuple(map(F, values))
    assert values and all(domain.contains(value) for value in values)
    maximum = max(map(abs, values))
    header = covering(maximum, bound) if maximum else None
    step = power(header) if header is not None else F(1)
    codes = [round(x / step) for x in values]
    decoded = [code * step for code in codes]
    error = max(abs(x - y) for x, y in zip(values, decoded))
    return dict(values=[integer(x / domain.quantum) for x in values], header=header, codes=codes,
                decoded=[str(x / domain.quantum) for x in decoded], error=str(error / domain.quantum), failure=error > tolerance)


class Evidence:
    def __init__(self, formats):
        self.formats, self.types, self.witnesses, self.lookup = formats, [], [], {}

    def get_type(self, name, bound, tolerance):
        domain = source(self.formats[name])
        key = name, bound, str(tolerance / domain.quantum)
        if key in self.lookup:
            return self.lookup[key]
        index = len(self.types)
        self.lookup[key] = index
        phase = classify(domain, bound, tolerance)
        units = lambda value: None if value is None else str(value / domain.quantum)
        result = dict(critical=phase.critical, step_units=units(phase.step), threshold_units=units(phase.threshold),
                      gap_units=units(phase.gap), successor_units=units(phase.successor), exceptional=phase.exceptional,
                      source_maximum=integer(phase.source_maximum / domain.quantum), highest_cover=phase.highest_cover)
        self.types.append(dict(format=name, q=bound, epsilon_units=key[2], source_relation="full-word-interval", phase=result))
        if phase.successor is not None:
            witness = self.program(index, phase.threshold, phase.successor, phase.step / 2, phase.successor,
                                   (phase.threshold, phase.successor), "boundary", True)
            assert witness["native_word_count"] == 2
            assert witness["maximum_fallbacks"] == (1 if phase.exceptional else 2)
        else:
            witness = self.program(index, F(0), phase.source_maximum, F(0), phase.source_maximum,
                                   (F(0), phase.source_maximum), "all-safe", False)
            witness["highest_halfstep_units"] = str(power(phase.highest_cover - 1) / domain.quantum)
            assert power(phase.highest_cover - 1) <= tolerance
        assert len(self.witnesses) == index
        self.witnesses.append(witness)
        return index

    def program(self, index, lower, upper, trigger, anchor, points, kind, complete):
        record = self.types[index]
        domain = source(self.formats[record["format"]])
        tolerance = F(record["epsilon_units"]) * domain.quantum
        rows = []
        for value in points:
            scalar = encode((value,), domain, record["q"], tolerance)
            a = encode((trigger, value), domain, record["q"], tolerance)
            b = encode((value, anchor), domain, record["q"], tolerance)
            rows.append(dict(z=integer(value / domain.quantum), scalar=scalar, a=a, b=b,
                             fallbacks=int(a["failure"]) + int(b["failure"])))
        return dict(kind=kind, type=index, lower=integer(lower / domain.quantum), upper=integer(upper / domain.quantum),
                    trigger=integer(trigger / domain.quantum), anchor=integer(anchor / domain.quantum),
                    positive_word_ranks=[rank(x, domain) for x in points], native_word_count=rank(upper, domain) - rank(lower, domain) + 1,
                    point_set_complete=complete, source_relation="full-word-interval", rows=rows,
                    maximum_fallbacks=max(row["fallbacks"] for row in rows))


def controls(evidence):
    edge = F(1, 2) - power(-18)
    specifications = (("bf16-boundary", "bf16", F(3, 8)), ("fp32-matched", "binary32", F(3, 8)),
                      ("fp32-left-edge", "binary32", edge), ("fp32-below-edge", "binary32", edge - power(-149)),
                      ("fp32-halfstep", "binary32", F(1, 2)), ("bf16-gradual", "bf16", F(0)),
                      ("fp32-gradual", "binary32", F(0)), ("bf16-top", "bf16", power(120)),
                      ("bf16-all-safe", "bf16", power(121)))
    records = [dict(name=name, type=evidence.get_type(fmt, 127, epsilon)) for name, fmt, epsilon in specifications]
    for record in records:
        record["witness"] = record["type"]
    index = records[1]["type"]
    domain = source(evidence.formats["binary32"])
    matched = evidence.program(index, F(127, 2), F(255, 4), F(1, 2), F(255, 4),
                               (F(127, 2), F(127, 2) + power(-18), F(255, 4)), "matched-full", False)
    assert matched["native_word_count"] == 65537 and matched["rows"][1]["fallbacks"] == 2
    records[1]["witness"] = len(evidence.witnesses)
    evidence.witnesses.append(matched)
    sparse = evidence.program(index, F(127, 2), F(255, 4), F(1, 2), F(255, 4),
                              (F(127, 2), F(255, 4)), "sparse-container", True)
    sparse.update(source_relation="sparse", native_word_count=2)
    try:
        classify(domain, 127, F(3, 8), source_relation="sparse")
    except ValueError:
        rejected = True
    else:
        rejected = False
    assert rejected and sparse["maximum_fallbacks"] == 1
    records.append(dict(name="semantic-support", type=index, witness=len(evidence.witnesses), rejected=rejected))
    evidence.witnesses.append(sparse)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    report = dict(status="started", revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  python=platform.python_version(), sources={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  general_proofs_executed=False, old_producers_replayed=False, hardware_energy=False,
                  simulator_speedup=False, neural_quality=False)
    save(output / "report.json", report)
    try:
        parents = {key: read_parent(*values) for key, values in PARENTS.items()}
        old_inputs = json.loads(parents["cofinal"][1]["inputs.json"])
        evidence = Evidence(json.loads(parents["word"][1]["formats.json"]))
        original = old_inputs["types"]
        assert len(original) == 184
        for index, row in enumerate(original):
            domain = source(evidence.formats[row["format"]])
            assert evidence.get_type(row["format"], row["q"], F(row["epsilon_units"]) * domain.quantum) == index
        control = controls(evidence)
        scalars = list(csv.DictReader(io.StringIO(parents["word"][1]["scalars.csv"].decode())))
        assert len(scalars) == 9472
        counts = dict(original_types=len(original), catalogue_types=len(evidence.types), reductions=0,
                      exceptional=0, nonexceptional=0, two_representatives=0, native_real_disagreements=0, controls=len(control))
        with (output / "checks.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("ordinal", "parentrow", "type", "chi", "representatives", "native_possible", "real_possible"))
            for ordinal, row in enumerate(csv.DictReader(io.StringIO(parents["cofinal"][1]["reductions.csv"].decode()))):
                index = int(row["type"])
                query = evidence.types[index]
                old = scalars[int(row["row"])]
                assert old["format"] == query["format"] and int(old["q"]) == query["q"]
                domain = source(evidence.formats[query["format"]])
                epsilon = F(query["epsilon_units"]) * domain.quantum
                native, real = F(old["error"]) > epsilon, F(old["real"]) > epsilon
                chi = query["phase"]["exceptional"]
                representatives = len(row["representatives"].split(";"))
                if not chi:
                    assert representatives == 1 and native == real
                writer.writerow((ordinal, row["row"], index, int(chi), representatives, int(native), int(real)))
                counts["reductions"] += 1
                counts["exceptional" if chi else "nonexceptional"] += 1
                counts["two_representatives"] += representatives == 2
                counts["native_real_disagreements"] += native != real
        assert counts["reductions"] == 38808 and counts["two_representatives"] == 5138
        binding = dict(parents={key: value[0] for key, value in parents.items()}, source_relation="full-word-interval",
                       original_types=184, original_reductions=38808, parent_scalar_cases=9472,
                       old_scalar_extrema="Trusted immutable inputs from the completed parent audit, not replayed here")
        for name, value in (("inputs.json", binding), ("types.json", evidence.types),
                            ("witnesses.json", evidence.witnesses), ("controls.json", control)):
            save(output / name, value)
        report.update(status="passed", counts=counts, witness_programmes=len(evidence.witnesses),
                      table_hashes={name: sha256((output / name).read_bytes()).hexdigest()
                                    for name in ("inputs.json", "types.json", "checks.csv", "witnesses.json", "controls.json")})
    except Exception as error:
        report.update(status="failed", failure=repr(error))
        raise
    finally:
        save(output / "report.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
