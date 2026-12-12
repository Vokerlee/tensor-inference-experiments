# Complete causal group-state evidence

Source: `d7dd127466ca5330d068c3efbbc7909cc8e4a668`, immutable tag
`research/causal-range-state-source-20261213-xz`.
[Successful hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49030566878),
job 150813300329. CPython 3.12.16, standard library only. No local numerical
execution, neural inputs, model weights, additional matrix products or packages.

## Retained files

- `evidence.zip`: complete four-member hosted capsule, 5,169,840 bytes.
- `hosted.log.gz`: complete 6,975,197-byte successful job log, losslessly
  compressed to 5,208,273 bytes, including the original capsule framing.
- `first-retention-failure.log.gz`: complete first job log. Its numerical
  checks passed, but its gzip evidence exceeded the unchanged 8 MiB cap.
- `manifest.json`: exact member/file hashes, run/job/source identities and
  first-failure linkage. README is descriptive, not a hashed capsule member.

The ZIP contains:

| Member | Bytes | Contents |
|---|---:|---|
| `headers.bin` | 195840 | Every finite nonnegative BF16 word and its two steps |
| `streams.jsonl.xz` | 5111936 | Every fixed stream, stage, state and access event |
| `report.json` | 66149 | Provenance, full structured-case inventories and totals |
| `audit.json` | 326 | Independent complete-replay result |

No stage or negative case was dropped. `headers.bin` consists of 32,640
little-endian `<Hhh` rows: BF16 magnitude word, INT8 exponent, INT4 exponent.
The zero convention uses signed sentinel −32768 for both exponents. These
are integer-code steps, not guarantees of finite reconstructed BF16 products.

Decompressing the XZ member yields one JSON object per stream, in frozen
case order. Each object includes exact source words, groups, arrival order,
atoms, every header/arrival snapshot, all indexed and scanning access events,
final codes, batch states, raw-source codes and complete cost inventories.
Snapshots include every scalar code/continuation bit, header, active bitmap,
owner-list pointer and head. Operation records retain values and indices;
the auditor independently reconstructs them using original-source queries
and Python lists instead of the producer's owner-pointer implementation.

The explicit layouts, control-field inventories and operation counts are
logical model choices. They are not actual Python heap sizes, physical
transactions, a complete arithmetic lowering, measured energy or device time.
The exact-integer/Fraction reference machinery is not proposed hardware.
Physical packing, bank service, arithmetic workspace and implementation of
compiled address maps remain separate obligations.

## First failure and lossless recovery

[Run49030294039](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49030294039),
source `fb0c6e68ee3b9fa309d671892307f06ef07f6e4a`, passed 7 tests and the entire
independent numerical replay. Its 10,955,294-byte `streams.jsonl.gz` prevented
capsule retention. The failure log and original immutable tag
`research/causal-range-state-source-20261213` are retained.

Only lossless evidence encoding changed. The successful producer streamed
the SAME complete JSON lines into XZ and simultaneously regenerated the
original gzip into a hash-only sink. It required the exact first-run gzip
length and SHA256
`98c3533950a0afd299a23348ce8ed9b8651f7f09d90131926a75d7aa959bef47`.
No input, numerical state, operation ledger, result threshold or resource cap
changed. The legacy gzip is regenerable; its redundant bytes are not retained.

## Reproduction

Use the immutable successful source and the pinned interpreter. The hosted
workflow records 512 MiB memory, 180 CPU seconds and 200 wall seconds per
numerical step, an 8-minute job bound and an 8 MiB capsule ceiling.

```sh
python -m unittest discover -s tests -p test_causal_range_state.py -v
python scripts/probe_causal_range_state.py --output results/causal-range-state
python scripts/audit_causal_range_state.py results/causal-range-state
```

The producer requires a clean source checkout and a new output directory.
The locally retained capsule was checked by byte hashes and metadata only;
its numerical replay ran on the hosted runner.
