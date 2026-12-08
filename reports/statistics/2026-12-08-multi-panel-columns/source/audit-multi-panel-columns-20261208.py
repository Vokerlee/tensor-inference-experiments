"""Independent arena/count replay for the private multi-panel control."""

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from array_evidence_audit import digest
from audit_joint_raw_winograd import replay
from experiment_evidence import save_report, source_provenance


def axis(length, tile):
    windows = (length + 1) // 2
    extents = [min(length,2*min(first+tile,windows)+1)-max(0,2*first-1)
               for first in range(0,windows,tile)]
    return len(extents), max(extents), sum(extents)


def main():
    root = Path.cwd()
    parent = root/'results/multi-panel-columns-private-20261208/report.json'
    current = json.loads(parent.read_text())
    assert current['status']=='complete'
    prior = root/current['parent']['path']
    payload = gzip.decompress(prior.read_bytes())
    assert hashlib.sha256(payload).hexdigest()==current['parent']['payload_sha256']
    old = json.loads(payload)
    checked, cache_proofs, matched, views = 0, set(), 0, Counter()
    paired=[]
    for profile in current['profiles']:
        shape,policy,block = profile['shape'],profile['policy'],profile['panel_block']
        height,width,channels,outputs = (shape[key] for key in ('height','width','channels','outputs'))
        groups,panels = (channels+255)//256, outputs//128
        phases = panels//block if policy['loop']=='panel' else 1
        distinct = 16*groups*(block if policy['loop']=='panel' else panels)
        controls=[row for item in old['profiles'] if item['shape']==shape and item['line_bytes']==0
                  and item['policy']['cache']=='mru' and item['policy']['weights']=='padded'
                  for row in item['frontier']]
        assert len(controls)>0
        # Actual within-phase context order differs from N-outer, but is a
        # fixed permutation of distinct (panel,K,plane) identities every cohort.
        context_order=[(n,g,4*i+j) for g in range(groups) for j in range(4)
                       for i in range(4) for n in range(block if policy['loop']=='panel' else panels)]
        assert len(context_order)==len(set(context_order))==distinct
        for row in profile['frontier']:
            ty,tx = row['tile_windows']
            y,x = axis(height,ty),axis(width,tx)
            windows,pixels,cohorts = ty*tx,y[1]*x[1],y[0]*x[0]
            slots,k = row['cache_slots'],min(channels,256)
            sizes=dict(raw_bf16_source=2*pixels*(channels if policy['source']=='retained' else k),
                       operand_codes=4*windows*k,operand_steps_or_fifo=16*windows,
                       transform_scratch=16*k,weight_expansion_staging=0,
                       frontend_control=4096,im2col_argument_reserve=0,
                       cached_weight_codes=32768*slots,cached_weight_steps=512*slots,
                       weight_slot_directory=8*slots)
            offset=0
            for name,size in sizes.items():
                offset=(offset+63)//64*64
                assert row['arguments'][name]==dict(offset=offset,bytes=size)
                offset+=size
            assert row['argument_reserved_bytes']==(offset+63)//64*64<=2*1024**2
            assert row['result_reserved_bytes']==(3072*windows+4096)*block+512<=2*1024**2
            key=distinct,cohorts,slots
            actual=replay(*key,'mru')
            minimum=replay(*key,'min')
            assert actual['misses']==minimum['misses']
            cache_proofs.add(key)
            source_passes=panels//block
            if (policy['source']=='retained' or groups==1) and (policy['loop']=='cohort' or cohorts==1):
                source_passes=1
            total_windows=((height+1)//2)*((width+1)//2)
            expected=dict(windows=windows,source_pixels=pixels,cohorts=cohorts,groups=groups,panels=panels,
                          distinct_contexts_per_phase=distinct,cache_phases=phases,
                          weight_fetches=actual['misses']*phases,source_passes=source_passes,
                          general_source_bytes=2*y[2]*x[2]*channels*source_passes,
                          general_weight_code_bytes=actual['misses']*phases*32768,
                          general_weight_scale_bytes=actual['misses']*phases*512,
                          array_context_activations=16*groups*panels*cohorts,
                          array_program_code_bytes=16*groups*panels*cohorts*32768,
                          weight_cache_tag_writes=actual['misses']*phases+slots*phases,
                          frontend_scalar_additions=32*total_windows*channels*(panels//block),
                          frontend_source_value_reads=32*total_windows*channels*(panels//block),
                          frontend_abs_values=16*total_windows*channels*(panels//block),
                          frontend_maximum_comparisons=16*total_windows*(channels-groups)*(panels//block),
                          frontend_scale_rows=16*total_windows*groups*(panels//block),
                          frontend_division_values=16*total_windows*channels*(panels//block),
                          dense_input_vectors=16*total_windows*groups*panels,
                          matrix_lhs_payload_bytes=16*total_windows*groups*panels*256,
                          matrix_output_payload_bytes=16*total_windows*groups*panels*512,
                          useful_integer_macs=16*total_windows*channels*outputs,
                          padded_integer_macs=16*total_windows*groups*panels*256*128,
                          receiver_float_additions=(28*groups-4)*total_windows*panels*128,
                          final_fp32_output_bytes=4*height*width*outputs,
                          operand_code_valid_writes=16*total_windows*channels*(panels//block),
                          operand_code_valid_reads=16*total_windows*channels*panels,
                          operand_step_writes=16*total_windows*groups*(panels//block),
                          operand_step_reads=16*total_windows*groups*panels)
            for name,value in expected.items():
                assert row[name]==value,(name,row[name],value)
            # Compare at the exact same spatial rectangle as the saved B1
            # column control. Both use the entire retained-column inventory.
            if block>1:
                baseline_profile=next(item for item in current['profiles'] if item['shape']==shape and item['policy']==policy and item['panel_block']==1)
                baseline=next((item for item in baseline_profile['frontier'] if item['tile_windows']==row['tile_windows']),None)
                if baseline is not None:
                    assert row['frontend_scalar_additions']*block==baseline['frontend_scalar_additions']
                    assert row['dense_input_vectors']==baseline['dense_input_vectors']
                    paired.append(dict(shape=shape,policy=policy,block=block,tile=row['tile_windows'],
                        old_program_bytes=baseline['array_program_code_bytes'],new_program_bytes=row['array_program_code_bytes'],
                        old_additions=baseline['frontend_scalar_additions'],new_additions=row['frontend_scalar_additions'],
                        old_general_bytes=baseline['general_source_bytes']+baseline['general_weight_code_bytes']+baseline['general_weight_scale_bytes'],
                        new_general_bytes=row['general_source_bytes']+row['general_weight_code_bytes']+row['general_weight_scale_bytes']))
            checked+=1
        if block==1:
            matched+=1
        else:
            actual_fresh=sum(not any(all(control[axis]<=row[axis] for axis in current['frontier_axes']) for control in controls) for row in profile['frontier'])
            recorded=next(item for item in current['comparisons'] if item['shape']==shape and item['policy']==policy and item['panel_block']==block)
            assert recorded['not_dominated_by_any_old_control']==actual_fresh
            views[str(block)]+=actual_fresh
    assert matched==current['baseline_profiles_exact']==16
    output=root/'results/multi-panel-columns-audit-20261208'
    output.mkdir(exist_ok=False)
    report=dict(status='complete',**source_provenance(root,['audit_joint_raw_winograd.py','array_evidence_audit.py']),
                prototype_sha256=digest(Path(__file__)),parent=dict(path=str(parent.relative_to(root)),sha256=digest(parent)),
                checks=dict(profiles=len(current['profiles']),frontier_rows=checked,exact_baseline_profiles=matched,
                            independent_cache_replays=len(cache_proofs),nondominated_views_by_block=dict(views)),
                same_rectangle_comparisons=paired,
                scope=['Independent arena/count and chronological MRU/MIN checks, not numerical inference, bank feasibility or a complete energy model.',
                       'Nondominance is limited to the old nine-axis count inventory. It is not a physical Pareto frontier, optimal scheduling claim or novel blocking algorithm.'])
    save_report(output/'report.json',report)
    print(json.dumps(report['checks'],indent=2),flush=True)
    print('MATCHED_RECTANGLES',len(paired),flush=True)


if __name__=='__main__':
    main()
