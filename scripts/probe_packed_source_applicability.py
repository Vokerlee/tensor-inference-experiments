"""Profile frozen SANA/LTX words under an explicit finite rounding law."""

import argparse
from array import array
import ast
from hashlib import sha256
import json
from pathlib import Path
import resource
import struct
import subprocess
import sys
import time
import zipfile

from packed_source_precision import (
    E4_WORDS, GROUP, RECORD, cohorts, matching, normalize, probability,
    scale, source_digest,
)


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/packed-source-applicability-20261215"
PROTOCOL_SHA = "37c50692f7b85a495e6795f32d4bd45ecbd4c49b7271494891981b34de5a6a2c"
SOURCES = (
    "scripts/packed_source_precision.py", "scripts/probe_packed_source_applicability.py",
    "scripts/audit_packed_source_applicability.py", "scripts/check_packed_source_applicability.py",
    ".github/workflows/packed-source-applicability.yml", "scripts/research_log_capsule.py",
    "data/packed-source-applicability-20261215/protocol.json",
    "data/packed-source-applicability-20261215/inputs.zip",
)


def load_inputs(protocol):
    result = {}
    with zipfile.ZipFile(INPUT / "inputs.zip") as z:
        for item in protocol["inputs"]:
            raw = z.read(item["id"] + ".npy")
            if sha256(raw).hexdigest() != item["member_sha256"]:
                raise ValueError("frozen input member changed")
            if raw[:6] != b"\x93NUMPY":
                raise ValueError("NPY signature")
            size = 2 if raw[6] == 1 else 4
            length = int.from_bytes(raw[8:8 + size], "little")
            header = ast.literal_eval(raw[8 + size:8 + size + length].decode().strip())
            if (header["descr"] != "<f4" or header["fortran_order"]
                    or list(header["shape"]) != item["header"]["shape"]):
                raise ValueError("frozen NPY header changed")
            values = array("I")
            values.frombytes(raw[8 + size + length:])
            if sys.byteorder != "little":
                values.byteswap()
            result[item["id"]] = values
    return result


def new_summary():
    return dict(groups=0, values=0, source_bf16=0, exact_probability=0,
                target_exact=0, normalized_zero=0, target_subnormal=0,
                target_normal=0, biased=0, maximum_bias_word=0,
                invalid_groups=0, widths=[0] * 17, matching_masks=[0] * 8,
                default_quads=0, repair_only_quads=0, unmatched_quads=0,
                unbiased_default_quads=0, unbiased_after_choice_quads=0)


def execute(output, expected_protocol):
    started = time.monotonic()
    raw_protocol = (INPUT / "protocol.json").read_bytes()
    if expected_protocol != PROTOCOL_SHA or sha256(raw_protocol).hexdigest() != PROTOCOL_SHA:
        raise ValueError("protocol identity")
    protocol = json.loads(raw_protocol)
    arrays = load_inputs(protocol)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, protocol_sha256=PROTOCOL_SHA, status="running",
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
                  source_sha256={p: sha256((ROOT / p).read_bytes()).hexdigest() for p in SOURCES},
                  inputs=[dict(id=x["id"], member_sha256=x["member_sha256"]) for x in protocol["inputs"]],
                  probability_reference="Computed normalized FP32 words; normalization error and downstream task quality are separate",
                  cohorts=[], summaries={}, scope="Source-only declared word model; no device, receiving output, neural quality, energy or novelty claim")
    with ((output / "groups.bin").open("wb") as groups,
          (output / "probabilities.bin").open("wb") as records,
          (output / "layouts.bin").open("wb") as layouts):
        for name, rows, row_count, columns in cohorts(arrays):
            report["cohorts"].append(dict(name=name, rows=row_count, columns=columns))
            for kind in ("pot", "linear"):
                report["summaries"][name + "/" + kind] = new_summary()
            actual_rows = 0
            for row in rows:
                actual_rows += 1
                for start in range(0, columns, 256):
                    source = list(row[start:start + 256])
                    logical = len(source)
                    source += [0] * (256 - logical)
                    digest = source_digest(source)
                    maximum = max(w & 0x7FFFFFFF for w in source)
                    for kind in ("pot", "linear"):
                        stats = report["summaries"][name + "/" + kind]
                        stats["groups"] += 1
                        stats["values"] += logical
                        scale_word, max_bias, current, flag_list = 0, 0, bytearray(), []
                        details = []
                        try:
                            scale_word = scale(maximum, kind)
                            if scale_word in (0, 0x7F800000):
                                raise ValueError("unavailable scale")
                            for word in source:
                                normalized = normalize(word, scale_word)
                                count, flags, bias, exact = probability(normalized, word)
                                current.extend(RECORD.pack(normalized, count, flags))
                                flag_list.append(flags)
                                max_bias = max(max_bias, bias)
                                details.append((normalized, flags, bias, exact))
                            status = 0
                        except ValueError:
                            # A refused group remains present in all ordered records.
                            status = 1
                            max_bias = 0
                            stats["invalid_groups"] += 1
                            current = bytearray(RECORD.pack(0, 0, 128) * 256)
                            flag_list = [128] * 256
                        if status == 0:
                            for normalized, flags, bias, exact in details:
                                stats["source_bf16"] += bool(flags & 64)
                                stats["exact_probability"] += bool(flags & 32)
                                stats["widths"][flags & 31] += 1
                                stats["target_exact"] += exact
                                absolute = normalized & 0x7FFFFFFF
                                stats["normalized_zero"] += absolute == 0
                                stats["target_subnormal"] += 0 < absolute < E4_WORDS[8]
                                stats["target_normal"] += absolute >= E4_WORDS[8]
                                stats["biased"] += bias != 0
                        groups.write(GROUP.pack(maximum, scale_word, logical, status, max_bias, digest))
                        records.write(current)
                        stats["maximum_bias_word"] = max(stats["maximum_bias_word"], max_bias)
                        for first in range(0, 256, 4):
                            flags = flag_list[first:first + 4]
                            code = 152 if status else matching(flags)
                            layouts.write(bytes([code]))
                            if status:
                                continue
                            mask = code & 7
                            exact = all(f & 32 for f in flags)
                            stats["matching_masks"][mask] += 1
                            stats["default_quads"] += bool(mask & 1)
                            stats["repair_only_quads"] += not mask & 1 and mask != 0
                            stats["unmatched_quads"] += mask == 0
                            stats["unbiased_default_quads"] += exact and bool(mask & 1)
                            stats["unbiased_after_choice_quads"] += exact and mask != 0
            if actual_rows != row_count:
                raise ValueError("source row count")
    report["status"] = "complete"
    report["output_sha256"] = {p.name: sha256(p.read_bytes()).hexdigest()
                                for p in output.glob("*.bin")}
    report["wall_seconds"] = time.monotonic() - started
    report["peak_rss_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "summaries": report["summaries"],
                      "wall_seconds": report["wall_seconds"], "peak_rss_KiB": report["peak_rss_KiB"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    execute(args.output, args.protocol_sha256)


if __name__ == "__main__":
    main()
