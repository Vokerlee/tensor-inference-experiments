# Complete native word-interval envelope evidence

Canonical source `40139979d5777003b2e24fc39d0110266fa2c53a`, immutable tag
`research/word-interval-envelope-source-20261213`.
[Hosted run49087325805](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49087325805)
and [job150995761366](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49087325805/job/150995761366)
passed eight tests, the complete frozen producer and independent integer auditor
on the first run. Python3.12.16 standard library only; no models or packages.

The203,650-byte `evidence.zip` preserves all eight files,3,149,820 uncompressed bytes:

- `formats.json`: complete small alphabets and native BF16/binary32 word bindings.
- `scalars.csv`: all9,472scalar intervals and exact candidate/literal/real bounds.
- `pairs.csv`: all43,984ordered interval pairs and complete source-rectangle bindings.
- `triples.json`: all24native triples with all424literal source tuples.
- `controls.json`: precision/parity/subset/coupling and native-trimming controls.
- `oracle.json`:5,946independently encoded point tuples and exact factorization.
- `report.json`: source revision, six executed-file hashes, complete counts and scope.
- `audit.json`: independent counts, four corruption rejections and import checks.

`hosted.log.gz` retains the full successful job log, including the original
lossless capsule. `manifest.json` binds all members, sources, log and run/job.
No numerical record was sampled or replaced with averages. Repeated source
tuples are shared through exact indices, preserving every admitted product.

Extract into an empty directory, or use the immutable source workflow to rerun:

```sh
python -m unittest discover -s tests -p test_word_interval_envelopes.py -v
python scripts/probe_word_interval_envelopes.py --output results/word-interval-envelopes
python scripts/audit_word_interval_envelopes.py results/word-interval-envelopes
```

The auditor imports no candidate, producer, old quantizer helper, NumPy or Torch.
It encodes literal source words in integer minimum-subnormal units, then reduces
the complete source products. It does not derive expected errors from the
candidate's anchor rule. The workflow bounds virtual memory to256MiB and the
job to8minutes, without hosted artifacts or caches. Local handling retained
bytes/hashes and read report/audit metadata without numerical execution.

The source formats include gradual subnormals; the quantizer has ideal unbounded
dyadic scales and real reconstruction. This does not certify FTZ, NaNs, signed-zero
observability, decoded-result overflow, a physical instruction or neural quality.
All actual source intervals, source factorization and their acquisition remain paid.
