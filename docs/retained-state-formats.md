# Packed intermediate-state numerical controls

`scripts/retained_state_formats.py` provides reusable NumPy encoding and decoding
for FP32 tensors with channels in the last dimension. The established controls
are FP32, FP16, BF16, power-of-two scaled FP16 and symmetric scaled INT8/12/16.
Each physical cohort has 16, 32, 64, 128 or 256 channels. The final cohort is
zero-padded; leading dimensions identify independent cells.

```python
import numpy as np
from retained_state_formats import decode, encode, error_energy

values = np.array([[32768, 3, 5, 7]], dtype=np.float32)
state = encode(values, "scaled-int16", group=128)
restored = decode(state)  # [[32768, 4, 4, 8]]: round to nearest, ties to even
cohort_squared_error = error_energy(values, state)
```

For integer width `b`, the current absolute maximum `a` selects the smallest
integer `e` such that `a <= (2**(b-1)-1) * 2**e`. Codes are rounded to nearest,
ties to even, and reconstructed as `code * 2**e`. All-zero cohorts use exponent
zero. There is no activation calibration or model-specific parameter selection.
Scale selection in this oracle uses FP64 containment; a target integer observer
needs a separately validated implementation.

Scaled FP16 uses `frexp(a).exponent - 15`, or zero for an all-zero cohort, before
FP16 rounding. BF16 rounds FP32 words to nearest with even ties. FP32 is a
byte-exact control, including signed zeros. Integer zero cannot preserve the
sign of a negative FP32 zero.

`PackedState.payload_bytes` counts actual code and INT16 exponent containers,
including padding. INT12 deliberately uses INT16 containers; no twelve-bit
packing or reader is implemented. A complete 128-channel scaled INT16 cohort
uses 256 code bytes and two exponent bytes, compared with 512 FP32 bytes. A
48-channel tail still uses 258 bytes and can be larger than its 192 valid FP32
bytes. This distinction matters when accounting for narrow outputs.

Nonfinite inputs, malformed storage and nonfinite FP32 reconstruction raise
`ValueError`. A finite FP32 input can still round to an overflowing reconstructed
value in a narrower format. The caller must implement an explicit fallback if
its policy needs one; the module never silently changes format or clips values.
Empty leading batches are supported, but the channel dimension must be positive.

`error_energy` returns squared restoration error in FP64 for each cohort. These
values describe the local storage operation. They do not establish final model
accuracy or bound error after unknown subsequent computations. In particular,
cancellation can make a small stored-state error significant relative to the
final output.

This module does not implement a banked memory, allocation/liveness schedule,
physical transfer protocol or target timing/energy model. Repeated state stores,
headers, channel padding, reductions, read/write ports, live FP32 workspaces and
alternative algorithms all require separate accounting. It introduces no claim
that block floating-point or intermediate-result quantization is new.

## Ordered retained linear sums

`retained_linear_sum.accumulate` consumes FP32 `[terms,...,channels]`
contributions and an FP32 `[outputs,terms]` coefficient matrix. It multiplies
and adds in the given term order. Zero coefficients do not update a state; an
output's final nonzero contribution does not cause an intermediate store.
Every earlier update is explicitly encoded and decoded in the selected format.

The returned events contain codes, exponents and cohort storage-error energies.
FP32 follows the same events as lossy formats, making it a matched arithmetic
control. `valid_fp32_write_bytes` separately counts an unpadded FP32 comparator;
it must not be replaced by padded payload when a narrow output permits cheaper
FP32 storage. Operation counters describe performed scalar multiplies/adds,
including unit coefficients; optimized sign/shift implementations can differ.

This executor keeps contributions and every recorded state for numerical
auditing. It does not construct a bounded liveness/port schedule. Repeated
quantization errors need not be independent: later contributions can cancel
large existing values, leaving a previously small storage error significant.
