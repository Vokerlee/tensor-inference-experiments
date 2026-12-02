# Verify published evidence through Git

Local files, manifest hashes and successful local restoration do not establish
that every attachment was committed. Ignore rules can exclude raw logs while
leaving them available to local checks.

`scripts/verify_evidence_git.py` reads manifests and attachments from an immutable
Git revision. It rejects missing objects, directory escapes, conflicting aliases,
size/SHA256 mismatches and corrupted decompressed statistical payloads. Its batch
reader avoids one Git subprocess per attachment. It does not evaluate numerical
or scientific validity.

```sh
python scripts/verify_evidence_git.py --revision HEAD
python scripts/verify_evidence_git.py --revision origin/master \
    --prefix reports/statistics/2026-12-02-sana-causal-projection-risk
```

Run the first check after committing evidence and before publication. Fetch and
check the published revision afterwards. `--presence-only` checks membership and
manifest identities without hashing attachment contents; it is a weaker check.
If an owned attachment is ignored, stage that exact file explicitly and repeat
the check. Do not count an on-disk ignored file as published evidence.
