"""PRIVATE source-shared policy audit from preserved receiving-panel statistics."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report

root=Path.cwd()
path=root/'results/partial-product-probe-gate-private-20261208/report.json'
old=json.loads(path.read_text())
assert old['status']=='complete'
out=root/'results/shared-source-probe-audit-private-20261208'
out.mkdir(exist_ok=False)
records=[]
for operator in old['operators']:
    families=defaultdict(list)
    for panel in operator['panels']:
        families[panel['channel_start'],*panel['coordinate']].append(panel)
    for key,panels in sorted(families.items()):
        assert len({p['k'] for p in panels})==1
        assert all(len(p['rows'])==16 for p in panels)
        rows=[]
        for r in range(16):
            den=sum(p['rows'][r]['reference_energy'] for p in panels)
            err=sum(p['rows'][r]['error_energy'] for p in panels)
            true=float((err/den)**.5) if den else (0.0 if not err else None)
            samples={}
            for name in panels[0]['probe_columns']:
                scores=[p['rows'][r]['sample_relative_l2'][name] for p in panels]
                # Explicit conservative policy across consumer scores, not an estimator identity.
                samples[name]=None if any(s is None for s in scores) else max(scores)
            rows.append(dict(row=r,reference_energy=den,error_energy=err,relative_l2=true,max_consumer_sample_relative_l2=samples))
        records.append(dict(capture=operator['capture'],layer=operator['layer'],channel_start=key[0],coordinate=list(key[1:]),k=panels[0]['k'],consumer_panels=len(panels),rows=rows))
assert len(records)==30 and sum(len(r['rows']) for r in records)==480
summaries=[]
for tolerance in (.01,.02,.05,.1):
    for probe in records[0]['rows'][0]['max_consumer_sample_relative_l2']:
        for cadence in (1,4,8):
            counts=Counter()
            for family in records:
                last=None
                for row in family['rows']:
                    sampled=row['max_consumer_sample_relative_l2'][probe]
                    true=row['relative_l2']
                    current_probe=row['row']%cadence==0
                    chosen=(sampled is not None and sampled<=tolerance) if cadence==1 else (not current_probe and last is not None and last<=tolerance)
                    if current_probe: last=sampled
                    counts['source_rows']+=1
                    counts['scheduled_probe_rows']+=int(current_probe)
                    counts['low4_source_rows']+=int(chosen)
                    counts['false_accepts']+=int(chosen and (true is None or true>tolerance))
                    counts['admissible_rows']+=int(true is not None and true<=tolerance)
                    counts['missed_admissible_rows']+=int(not chosen and true is not None and true<=tolerance)
                    counts['raw_source_bytes']+=family['k']
                    size=family['k']+1 if not chosen else (family['k']+1)//2+3
                    counts['projected_source_bytes']+=((size+31)//32)*32
                    # Prepared int32 sum coeff traffic and 128-lane mul/add use on ALL consumers.
                    counts['correction_coefficient_padded_bytes']+=512*family['consumer_panels']*int(chosen)
                    counts['correction_vector_operations']+=2*family['consumer_panels']*int(chosen)
            counts['projected_source_bytes_saved']=counts['raw_source_bytes']-counts['projected_source_bytes']
            summaries.append(dict(tolerance=tolerance,probe=probe,cadence=cadence,same_row_oracle_diagnostic=cadence==1,counts=dict(counts)))
report=dict(status='complete',experiments=old['experiments'],source_sha256=old['source_sha256'],prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_sha256=digest(path),families=records,summaries=summaries,limitations=[
    'Metadata-only independent aggregation of recorded panel scalars. No receiving products or weights reloaded. No new model/capture/output arrays.',
    'ONE representation per source family shared across both components and ALL N panels. Each source row charged ONCE; previous panel report counted duplicated consumer-delivery edges, not unique source-cache storage.',
    'Measured full receiving error combines all consumers as sqrt(sum squared errors / sum A8 encoded output energy). Decision score is MAX sampled relative error over individual consumers, deliberately conservative but NOT a bound on unsampled columns.',
    'Cadence1 uses current A8 probe for every row and is only an optimistic information diagnostic, not deployable low-bit input-bandwidth saving. Cadence4/8 use previous scheduled A8 sample only; probe rows always retain A8 output.',
    'One1B mode for A8 or1B mode+2B residual mean for4bit rows,32B alignment. Original scale metadata common to both excluded. Prepared correction coeff reads counted as512B/context/use without claiming finite cache misses. Two128-wide correction operations/context/use. Source reduction/packing, coefficient retention, banks and control still unpriced.',
    'No real4bit hardware mode, partial-product observation circuit, physical probe permutation or output unpermutation implemented. Four fixed-column partial accumulators require a proposed integer PE modification; no extra online receiving GEMM allowed.',
    'References are encoded A8 products. No post-inverse/network/task guarantee, energy claim or novelty claim. Known mean-residual correction and bit decomposition remain controls.',
])
save_report(out/'report.json',report)
for case in summaries:
    if case['probe'] in ('first4','norm-quantile4'):
        print('SHARED_SOURCE_PROBE',case,flush=True)
