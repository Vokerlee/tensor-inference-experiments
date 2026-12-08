"""Known multi-N blocking control on the old column-cached F2 inventory.

No numerical kernels, new model inputs, products or physical timing claims.
Only a retained four-coordinate column can be shared across N panels without
changing weight-program order. The one-row rematerializing stream is a control,
not silently granted a column cache.
"""

from collections import Counter
from dataclasses import asdict
import gzip
import hashlib
import json
from math import ceil
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from joint_raw_winograd import (FRONTIER_AXES, Policy, argument_layout, axis_inventory,
                               cyclic_mru_misses, fixed_arguments, frontier, inventory,
                               pareto, weight_contract)
from raw_winograd_retention import Shape, arena, result_bytes


def blocked(shape, policy, block, *, argument_budget=2*1024**2, result_budget=2*1024**2):
    panels = shape.outputs//128
    assert policy.frontend == 'column' and policy.weights=='padded' and policy.cache=='mru'
    assert panels % block == 0
    phases = panels//block if policy.loop=='panel' else 1
    distinct = 16*ceil(shape.channels/256)*(block if policy.loop=='panel' else panels)
    bank = weight_contract(shape,policy)
    max_windows = (result_budget - 4096*block - 512)//(6*128*4*block)
    candidates=[]
    for y in axis_inventory(shape.height):
        if y[0]>max_windows:
            break
        for x in axis_inventory(shape.width):
            windows = y[0]*x[0]
            if windows>max_windows:
                break
            pixels = y[2]*x[2]
            fixed = fixed_arguments(shape,windows,pixels,policy,0)
            fixed_bytes=arena(fixed)[1]
            slots=min(distinct,max(0,(argument_budget-fixed_bytes)//(bank['code_bytes']+bank['step_bytes']+8)))
            while slots and argument_layout(fixed,bank,slots)[1]>argument_budget:
                slots-=1
            if not slots:
                continue
            counters=inventory(shape,policy,y,x,slots,bank)
            passes=panels//block
            if (policy.source=='retained' or counters['groups']==1) and (policy.loop=='cohort' or counters['cohorts']==1):
                passes=1
            fetches=phases*cyclic_mru_misses(distinct,counters['cohorts'],slots)
            counters.update(cache_phases=phases,distinct_contexts_per_phase=distinct,
                            weight_fetches=fetches,source_passes=passes,
                            general_source_bytes=2*y[3]*x[3]*shape.channels*passes,
                            general_weight_code_bytes=fetches*bank['code_bytes'],
                            general_weight_scale_bytes=fetches*bank['step_bytes'],
                            weight_cache_tag_writes=fetches+slots*phases)
            for name in ('frontend_scalar_additions','frontend_source_value_reads','frontend_abs_values',
                         'frontend_maximum_comparisons','frontend_scale_rows','frontend_division_values'):
                assert counters[name] % block==0
                counters[name]//=block
            total_windows=ceil(shape.height/2)*ceil(shape.width/2)
            counters.update(operand_code_valid_writes=16*total_windows*shape.channels*(panels//block),
                            operand_code_valid_reads=16*total_windows*shape.channels*panels,
                            operand_step_writes=16*total_windows*counters['groups']*(panels//block),
                            operand_step_reads=16*total_windows*counters['groups']*panels)
            row=dict(tile_windows=[y[0],x[0]],windows=windows,source_pixels=pixels,
                     argument_reserved_bytes=argument_layout(fixed,bank,slots)[1],
                     result_reserved_bytes=block*(result_bytes(windows,'online6')-512)+512,
                     panel_block=block,**counters)
            assert row['result_reserved_bytes']<=result_budget
            candidates.append(row)
    kept=pareto(candidates)
    for row in kept:
        fixed=fixed_arguments(shape,row['windows'],row['source_pixels'],policy,0)
        row['arguments']=argument_layout(fixed,bank,row['cache_slots'])[0]
    return dict(shape=asdict(shape),policy=asdict(policy),panel_block=block,
                candidate_count=len(candidates),frontier=kept)


def dominates(old,new):
    return all(old[name]<=new[name] for name in FRONTIER_AXES)


def main():
    root=Path.cwd()
    parent=root/'reports/statistics/2026-12-06-joint-raw-schedules/joint-raw-schedules-20261206/report.json.gz'
    raw=gzip.decompress(parent.read_bytes())
    old=json.loads(raw)
    assert old['status']=='complete'
    shapes=[Shape(128,128,1024,512),Shape(256,256,512,512),Shape(512,512,512,256),Shape(512,512,256,256)]
    output=root/'results/multi-panel-columns-private-20261208'
    output.mkdir(exist_ok=False)
    report=dict(status='running',**source_provenance(root,['joint_raw_winograd.py','raw_winograd_retention.py']),
                prototype_sha256=digest(Path(__file__)),parent=dict(path=str(parent.relative_to(root)),
                    archive_sha256=digest(parent),payload_sha256=hashlib.sha256(raw).hexdigest()),
                profiles=[],comparisons=[],scope=[
                    'Standard output-channel blocking baseline, not a new algorithm, dynamic precision policy, quality measurement or physical schedule.',
                    'Loop: cohort or N-block outer, then K, transform column, coordinate, N inside the block, spatial row. Retained four-coordinate codes/scales are shared across N. Each N preserves its original K/column arithmetic order.',
                    'Reserve the complete six-plane receiver and4096B controls for every active N panel; share only the512B retirement vector. Both arenas2MiB, padded fixed weight contexts, cold-start MRU scan, no im2col reserve.',
                    'Ordinary256B matrix input and128-FP32 output packets, all products and inverse work remain. Valid code accesses are logical, not physical bank transactions; queues/ports/overlap/energy unproved.',
                    'The old rematerializing stream has only one source-code row. Sharing its transforms without a retained column would require different weight programming or extra state, so it remains an unmodified strong control.'])
    for shape in shapes:
        controls=[]
        for source in ('retained','stripe'):
            for loop in ('cohort','panel'):
                for frontend in ('column','stream'):
                    policy=Policy(source,frontend,loop,'padded','mru')
                    profile=next(item for item in old['profiles'] if item['shape']==asdict(shape) and item['policy']==asdict(policy) and item['line_bytes']==0)
                    controls.extend(dict(row,control=dict(policy=asdict(policy),panel_block=1)) for row in profile['frontier'])
                policy=Policy(source,'column',loop,'padded','mru')
                for block in (1,2,4):
                    if (shape.outputs//128)%block:
                        continue
                    profile=blocked(shape,policy,block)
                    if block==1:
                        previous=next(item for item in old['profiles'] if item['shape']==asdict(shape) and item['policy']==asdict(policy) and item['line_bytes']==0)
                        # Every original field/arena/frontier point must survive unchanged.
                        for row,reference in zip(profile['frontier'],previous['frontier'],strict=True):
                            assert all(row[field]==value for field,value in reference.items() if field!='weight_replay'), (row,reference)
                        assert profile['candidate_count']==previous['candidate_count']
                    report['profiles'].append(profile)
        for profile in report['profiles']:
            if profile['shape']!=asdict(shape) or profile['panel_block']==1:
                continue
            fresh=[row for row in profile['frontier'] if not any(dominates(control,row) for control in controls)]
            report['comparisons'].append(dict(shape=asdict(shape),policy=profile['policy'],panel_block=profile['panel_block'],
                old_strong_frontier_points=len(controls),new_frontier_points=len(profile['frontier']),
                not_dominated_by_any_old_control=len(fresh),
                minimum_programming=min(profile['frontier'],key=lambda row:(row['array_program_code_bytes'],row['general_source_bytes']))))
        print('MULTI_PANEL',asdict(shape),flush=True)
    report.update(status='complete',frontier_axes=list(FRONTIER_AXES),
                  baseline_profiles_exact=16,profile_count=len(report['profiles']))
    save_report(output/'report.json',report)
    print(json.dumps([{key:item[key] for key in ('shape','policy','panel_block','not_dominated_by_any_old_control')} for item in report['comparisons']],indent=2),flush=True)


if __name__=='__main__':
    main()
