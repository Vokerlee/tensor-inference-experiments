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

`producer_grid_winograd.py` reconciles source-cell scales before fixed F2/F4
integer transforms. With signed working width w and symmetric INT8 source
limit127, the declared bases have absolute growth bounds4 and100. The
available exact-left-shift headroom is
`floor(log2((2**(w-1)-1)/(growth*127)))`. For each window/channel group, choose
`working_exponent=max(min_active_exponent,max_active_exponent-headroom)`.
Zero codes and boundary padding do not set that exponent. Wider spreads
require ties-to-even right shifts; reconciliation can lose information.

The16/24-bit working variants bound transformed integer magnitudes, then
reconcile subgroups to one final scale per physical K128/256 operand group.
Independent INT64 matrix products and FP64 rounding references check signed
ties, extreme scale spreads, exact headroom and empty padding. INT64 overflow
checks and FP64 diagnostics are oracle instrumentation, not proposed datapath
operations. A single-scale wider dot product is retained; no correction GEMM
or hidden independently scaled subproduct is added.

`producer_grid_convolution.convolution` executes these operands with the
existing prepared integer weights and FP32 inverse transform. Its floating
control uses the identical producer-grid source, isolating alignment/transform
effects from initial source quantization. Source storage/observer counters are
recorded once per convolution, while alignment counters include repeated
windows. The generic Torch tile iterator still extracts unused floating
windows; this oracle overhead must not be attributed to a target pipeline.

The model adapter quantizes a convolution's input inside that consumer call.
It receives an ordinary floating tensor; it does not yet replace the producer's
stored tensor for every reader in the network graph. Other readers keep their
original inputs. A compressed producer-storage implementation must check those
readers and vector operations, count any retained floating copy, and evaluate
their changed values if they instead consume the quantized representation.
Current source counters are representation ledgers, not avoided memory writes.
