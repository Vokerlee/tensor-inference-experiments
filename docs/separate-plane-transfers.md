# Bounded code and metadata write combining

Inline quantization metadata can erase an apparent payload saving. For example,
128 INT8 values plus a two-byte scale need one 256-byte transaction per cell
when cells are independently aligned, as do 128 BF16 values without a scale.

`packed_transfer_ledger.separate_planes` models a different explicit layout:
code and metadata streams have independent bounded flush batches. Two such
INT8 payloads fill one code transaction; 128 scale records fill one metadata
transaction. Across 128 cells that gives 64+1 transactions instead of 128,
conditional on legal packing. Single buffers hold 256 code bytes and 256
metadata bytes. Flushing every scale separately instead requires 64+128
transactions and loses against the inline alternative.

The ledger charges incomplete batches at each plane boundary. It excludes
raw observer retention, tags, output queues, additional concurrent buffers,
port arbitration, gather addressing and consumer metadata-cache traffic.
It counts writes for declared contiguous planes, not complete inference traffic
or hardware cycles. A producer/consumer schedule and bank mapping must justify
whether this format can be generated and consumed at the required cadence.

This is ordinary split-plane packing accounting, not a new compression method.
Keep it separate from numerical quality and from savings attributed to Winograd.
