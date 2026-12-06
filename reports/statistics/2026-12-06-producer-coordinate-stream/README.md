# Bounded producer-coordinate stream, complete frozen replay

All48 old operator cases pass:17,891,328 normalized integer codes and their
per-coordinate/window exponents match the original exact producer path.
There are1,216 coordinate checks across76 K groups. No weights or matrix
products were loaded; no new model-quality result is claimed.

At live K256 the row producer owns1024B INT16 transform scratch and512B low/high
INT8 row storage. A separate common-header table uses2*M bytes. The old header
has no free empty-cell flag: the declared preprocessing scans16*M*K live source
codes and16*M*ceil(K/128) exponent cells. Caller-owned source, downstream masks,
exponent lifetime, pair-retirement register and result planes remain additional.

One compressed JSON retains every coordinate fingerprint, presence histogram,
code/exponent identity, buffer and work counter. Successful bounded state/log
and the earlier rejected preflight are byte-exact hardlinks. Preflight found a
whole-file wrapper refactor since the historical parent, before native execution;
the corrected runner records both hashes, keeps strict unchanged encoder hashes
and requires every historical code/exponent identity.

Clean public native sourceff698eb3; all48 cases complete, process exit0,
maximum RSS564068KiB. This host footprint includes offline golden arrays and
Torch, not proposed SRAM. Golden gathered windows are validation arrays;
physical source gathering, banks, output rate and energy remain unproved.
