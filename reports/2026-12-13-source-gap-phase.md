# A parameter-only source-gap classifier survives the frozen check

The candidate identifies a regime in which a native-word refinement is
predicted to add no information to worst monotone fallback-score analysis over
a supplied source box. All 9,725 old reductions classified outside the gap band
have one retained representative and equal native/real possible-failure flags.
The independent finite check found no counterexample in the prescribed domain.
It does not prove the general classification or establish practical savings.

[Complete evidence and reproduction](statistics/2026-12-13-source-gap-phase/README.md),
[first successful run](https://github.com/Vokerlee/tensor-inference-experiments/actions/runs/49102562126).
Canonical source `f5a0f8e967e94f0cec23de3412d524c5caf7e1f6`; eight tests passed.

## The actual query and numerical model

One semantic binary source format has precision p, gradual subnormals and
minimum quantum Delta. Each coordinate has a full admitted native-word interval;
a Cartesian box is supplied. Every guard uses the SAME odd code bound q,
p at least bitlength(q)+1, and one fixed absolute tolerance. The quantizer
selects the least covering binary scale and nearest-even integer codes. Its
maximum absolute error determines low mode versus an identity fallback.

Scale and decoding are ideal and unbounded. Native source admission therefore
does not establish native decoder admission at the source-format top. FTZ,
clipping, flags, NaNs, signed-zero observations and other arithmetic need their
own contract. A caller's source-relation label is checked; independence or full
semantic support is not inferred automatically from endpoints or container dtype.

The proposed general observation is a maximum of a nondecreasing function of
fallback bits, allowing overlap between source scopes. It is not exact output
preservation, arbitrary signed comparisons, average cost, a persistent controller
or a whole-network quality criterion. Different q values, source-dependent
budgets and actual correlated outputs require separate treatment.

## The parameter-only prediction

The critical binary step s is the larger of twice Delta and the smallest
binary step whose halfstep exceeds the tolerance. Let T=q*s/2. If T fits the
source range, let g be the first native gap above T. The candidate marks the
query exceptional exactly when the tolerance is at least s/2-g. The upper
halfstep is always strictly above the tolerance at this critical scale.

This decision reads format/query parameters rather than activation values.
The proposed general reasoning predicts one native source dominating every
real-hull failure pattern outside the band. If correct, an equally informed
real-box analyzer already gives the same worst monotone score there. More exact
native-word analysis cannot improve that answer; generating its source enclosure
is still paid. Inside the band, overlapping tests can have incompatible adverse
sources. The general proof and topology/complexity consequences remain separate
mathematical work beyond this finite check.

## The complete reused-domain result

The test uses every one of the 184 old query types and 38,808 reductions;
there is no result-based selection or threshold fitting. The parent scalar
native/real error extrema are trusted immutable inputs from their completed
audit, rather than being recalculated by this campaign.

There are 29,083 exceptional rows and 9,725 nonexceptional rows. All 5,138
rows retaining two representatives are exceptional. All 5,632 native/real
possible-failure disagreements are exceptional. Every nonexceptional row has
one representative and equal flags. These diagnostic-domain counts establish
no activation prevalence or hardware benefit.

Ten directed controls augment the old domain. After type deduplication there
are 186 parameter records and 188 numerical programme records. Boundary
programmes retain the complete adjacent two-word source, both scalar encodings
and four actual pair encodings. Sources, headers, codes, reconstructed values,
errors and strict failure flags are all retained.

## What the boundary controls explain

At q127 and tolerance 3/8, BF16 has threshold T=63.5 and first successor 63.75.
For source z in those two adjacent words, test A quantizes `(0.5,z)` and test B
quantizes `(z,63.75)`. A fails only at 63.75; B only at 63.5. Both can fail,
but no admitted source makes them fail together. This gives maximum cumulative
fallback count one versus a sum of local maxima of two.

With the SAME interval endpoints and fixed test inputs, a full binary32 source
interval contains 65,537 words. Its native value 63.5+2^-18 makes BOTH tests fail,
attaining the two-action upper bound. Only the two endpoints and that witness
are evaluated; no exhaustive binary32 interval enumeration is claimed. Merely
upcasting the two BF16 values instead retains their sparse two-point support
and the incompatible flags. The classifier rejects that support as a full
binary32 interval.

Other controls check equality at the left band edge, one quantum below it,
and recomputation of the critical scale when tolerance reaches a halfstep.
Zero tolerance remains exceptional at the gradual quantum in both formats.
A finite-source-top example uses the admitted successor as its anchor when
the older coarse-grid anchor would exceed the source range. Its decoded values
remain exact ideal values, including values above native range. A large-budget
control certifies all-safe behavior through the highest possible cover and
halfstep; evaluating two illustrative endpoints does not prove that universal
bound by enumeration.

## Paid costs and evidence boundaries

The independent auditor uses integer source quanta, explicit RNE and actual
scalar-successor encodings to derive its expected regime flags. It imports no
candidate, producer, old numerical helper, NumPy or Torch. Four deliberately
corrupted records are rejected. Complete parent hashes, new outputs, source
bindings and hosted log are retained.

Tests used 0.09 user CPU / 0.16 wall seconds and 17,364 KiB maximum RSS; the producer
used 0.78 / 0.83 seconds and 48,912 KiB; the auditor used 0.80 / 0.85 seconds and 79,000 KiB.
These are hosted verification resources only. No local numerical execution,
model download, engine edit, source-pointer update or old evidence replacement
occurred.

The remaining use question is a complete paid path inside the relevant regime.
Reference enclosures, source lifetime, provenance, metadata service, real
transaction boundaries and downstream relations can dominate analysis cost.
The target still has 256-byte LHS vectors, BF16 K128/N128 or FP8 K256/N128 and
128 FP32 returns; uniform q127 integer codes are not its native FP8 instruction.
Generic constraint-solving and source-extremum machinery remain established
prior art. Neither the finite check nor the compact classifier establishes
scientific priority, a completed general apparatus, device energy savings or
simulator acceleration.
