# Exact normalization descriptors under deferred reduction orders

The replay uses three captured ConvNeXt V2 GRN sources from one
image and selected LTX convolution outputs under implicit im2col
and spatial \(F(2,3)\). The full GRN norm length is 3,136, with
384 channels per map. The LTX norm lengths are 256 and 1,024.
Captured values are converted to BF16, and the declared statistic
first squares them in binary32. The contents of the native
framework's reduction tree are outside the replay.

The source is divided into consecutive blocks of 32 values.
Each block uses a fixed pairwise binary32 tree. A later choice
selects one of three upper trees on those block roots: serial,
balanced, or four interleaved chains with a balanced final merge.
The GRN reader requests the normalized channel-norm ratios with
one prescribed mean order and epsilon. The RMSNorm reader
requests the reciprocal of the stabilized root mean square.
These are exact results of the declared finite recipe. Exact
evaluation of the full layer still needs its other operands.

## What survives a change of tree

The stored chunk roots suffice to reconstruct any of the three upper
trees exactly. A smaller table stores one descriptor vector plus
literal or short integer differences to the other two. For example,
the second GRN map has 2,408,448 bytes of BF16 source per call,
150,528 bytes of binary32 chunk roots, and 1,968 bytes in the
verified descriptor table. Chunk roots support every newly
specified upper tree on the same interface. The compact table
supports the three compiled choices and requires evaluating
their descriptor producers ahead of the reveal. Per channel,
one upper tree uses 97 additions and the union of the three
uses 290 distinct additions. Leaf work, square roots, ratios,
codec work, and delivery are separate.

An alternate tree crossing a chunk boundary needs a different
contract. For example, take \(H=2^{24}\) and the two sequences of
squared BF16 values \((H,1,1,1)\) and \((1,H,1,1)\). Both have
the contiguous rounded pair roots \((H,2)\) and exact total
\(H+3\). A binary32 serial sum in the zero-indexed order
\((0,2,1,3)\) gives \(H\) and \(H+4\), respectively.
Exact energy and matching chunk roots are insufficient to
identify that crossing tree.

On the second captured GRN map, 43 of 384 channel energies
agree across all three upper trees. Only 12 final normalized
coefficients agree. Comparing each alternative with the
balanced tree, 279 channel comparisons have equal energy for
that particular channel and a different normalized ratio.
The shared denominator changes when other channels change.
In the LTX RMSNorm comparisons the descriptor depends on
only that vector's scalar energy, so this coupling is absent.

## Where a scale contract removes the tree dependency

For nonnegative inputs on a common power-of-two grid, every
partial sum of a binary tree is at most the exact total.
If the exact total in units of that grid is at most \(2^{24}\)
and the grid and sums lie in the binary32 range, every partial
sum is representable exactly. Thus all binary32 addition
trees agree. This property concerns the squares after
quantization and has a different scope from approximation
error in the original activations.

The shared-scale controls select one covering dyadic scale for
each complete norm vector. The block controls select an
independent scale per 32 values. These are geometric comparisons:
obtaining a shared scale from a full stream requires that it
be supplied or available in time. The inexpensive width/scale
test sums the worst square bounds in common grid units. The
observed maximum-code variant replaces each worst square with
the group's actual maximum squared code times the group size.
The last counter computes the actual squared code sum.

| Corpus and format | Width and scales certify the whole leaf tree | Group maxima certify | Observed integer sums certify |
| --- | ---: | ---: | ---: |
| LTX INT8 block scales | 14/192 | 87/192 | 128/192 |
| LTX INT8 shared scale | 192/192 | 192/192 | 192/192 |
| ConvNeXt INT8 block scales | 0/1,152 | 0/1,152 | 244/1,152 |
| ConvNeXt INT8 shared scale | 0/1,152 | 216/1,152 | 1,149/1,152 |
| ConvNeXt INT4 block scales | 1,093/1,152 | 1,126/1,152 | 1,145/1,152 |
| ConvNeXt INT4 shared scale | 1,152/1,152 | 1,152/1,152 | 1,152/1,152 |

With one common dyadic scale and symmetric codes, a format-only
guarantee follows when \(NQ^2\le2^{24}\), with \(Q\) the
maximum code magnitude. The GRN INT4 bound \(3136\cdot7^2\)
fits, and \(3136\cdot127^2\) for INT8 exceeds the limit.
Absence of the certificate leaves the finite result open.

Across the three ConvNeXt maps the INT8 shared scale has
0.095–0.146% relative RMS channel-norm error from encoding,
versus 0.0246–0.0318% for block scales. The common-scale INT4
control reaches 3.43–8.19% by the same norm metric. These
errors are computed from the norms of the encoded source
and the BF16 source, separate from the differences caused
by the choice of finite tree. The arithmetic freedom given
by a common scale can have an accuracy cost.

The [final hosted replay](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/50145455450)
checked 302 controls and seven captured corpora. It agrees
with the previous successful snapshot on all shared fields.
The [index](index.json) binds the evidence to 12 frozen
source or input files. The first run failed on a missing
standard-library import. The experiment contains no device
timing, measured energy, or accuracy results for a complete
changed model.
