# The covering-scale witness on BF16 and FP16 sources

The [earlier shared-source check](../2026-12-21-shared-dyadic-rounding/README.md)
uses an integer source interval. A group
with an observed minimal covering scale
has at least one source above the previous
scale's cap. This control checks the finite
source states available to such a witness
before a separate branch rounds to a finer
step. The encoding parameters follow the
[RISC-V format table](https://docs.riscv.org/reference/isa/v20260120/unpriv/bfloat16.html).

Enumerate the 32,640 nonnegative finite BF16
encodings and 31,744 nonnegative finite
binary16 (FP16) encodings. Check conversion
against the existing BF16 decoder and
Python's binary16 decoder. Compute exact
integer rounding errors in the common
smallest BF16 positive lattice unit.
Nearest-even rounding is odd, so these
records also determine the signed mirror.
Test coarse symmetric INT4- and INT8-style
limits for five scale exponents. The other
branch's finer integer code is assumed to
have range to avoid saturation.

At coarse step one with symmetric limit
127 the witnessed source magnitude is
greater than 63.5 and at most 127.
The BF16 witness tail uses a grid of
at least one quarter. FP16 offers a
grid as fine as one thirty-second
near that threshold. For the other
branch at step one quarter, the signed
bounds differ as follows.

| Source format | Error radius from the cap alone | Error radius on a required witness | Exact radius for a four-source unit dot with a witness |
|---|---:|---:|---:|
| BF16 | 1/8 | 0 | 3/8 |
| FP16 | 1/8 | 1/8 | 1/2 |

The four-source values assume independent
source encodings before the condition.
Exactly one source can witness the scale
while the three others attain their
error extrema. For FP16 all four can
attain the extrema including a witness.
Witnesses are recorded in the machine-
readable output. With BF16 and other
step one half, the nonnegative witness
errors are only between zero and one
quarter. At step one the witness attains
both half-step signs. Thus the useful
information depends on the chosen
rounding branch and receiver direction.
There is no device or model run.

```sh
python3 -B scripts/check_float_scale_witness.py --output /tmp/float-scale-witness.json
```

[Hosted run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50826732257)
at `44d7feedde55f09efda85e9c13ec1021bd2c3e62`
produced [result.json](result.json). The restored
payload matched the SHA256 printed by the run.
