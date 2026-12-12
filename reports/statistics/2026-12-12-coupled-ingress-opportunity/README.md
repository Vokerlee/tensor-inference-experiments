# Paired ingress: complete conditional-MSE diagnostic evidence

See [the interpretation](../../2026-12-12-coupled-ingress-opportunity.md).

`evidence.zip` contains eight statistics containers with all P256 counts,
source/weight exponents, exact code pair Grams and per-row MSE controls,
plus `report.json` and independent `audit.json`. `manifest.json` binds all
members, tested source and immutable input/native-baseline parents. No model
parameters are stored. No random trials were used.

Run 48919362459 / job 150454379642 passed five tests and complete independent
replay at `176a510e7e1cc220cc32bc4565f1e2415d20e07c`; source tag
`snapshot/coupled-ingress-opportunity-2026-12-12` retains that revision.

Restore the byte-exact hosted log without another retained copy of the capsule:

```sh
python3 scripts/research_log_archive.py restore \
    reports/statistics/2026-12-12-coupled-ingress-opportunity/hosted-log.json.gz \
    reports/statistics/2026-12-12-coupled-ingress-opportunity/evidence.zip \
    /tmp/coupled-ingress.log
```

This establishes saved-input numerical expected-error comparisons and exact
metadata checks. It does not certify native randomness/arithmetic, tail risk,
whole-network task quality, hardware timing, energy or algorithmic novelty.
