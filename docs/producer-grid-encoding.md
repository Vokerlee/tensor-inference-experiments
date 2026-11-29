# Producer-grid source encoding

`scripts/producer_grid.py` observes disjoint spatial/channel cells and encodes
each source value once. Overlapping convolution windows gather those same
codes and scales. This differs from independently quantizing each window.

The Torch oracle materializes the padded source. It does not establish an
implementable streaming/bank schedule. `statistics()` separates unique values,
allocated spatial/channel padding, hypothetical INT16 scale metadata and actual
Torch byte storage. Logical INT4 codes are still stored in INT8 containers;
reported packed bytes are conditional representation sizes.

Gathered windows retain a scale for each producer-cell/channel-group region.
They cannot enter an ordinary integer Winograd transform until those scales
are reconciled. `reconstructed()` supplies a floating control using exactly
the same encoded source. Exact-zero boundary padding does not read repeated
edge values. A window batch limit bounds extraction, not initial grid storage.

Directed tests compare independent cell quantization, original source tails,
boundary padding and overlapping-window reconstruction. They do not establish
complete-network quality or novelty.
