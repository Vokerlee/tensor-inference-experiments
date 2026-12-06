"""Summarize measured fidelity, current choices and explicitly partial work."""
import json
from pathlib import Path

root = Path.cwd()
rows = []
raw_controls = {}
for path in sorted((root/'results').glob('cpu-sana-dynamic-*/report.json')):
    report = json.loads(path.read_text())
    if 'cases' not in report:
        continue
    assert report['status'] == 'complete'
    key = (report['crop']['index'],report['crop']['latent_size'])
    original, raw, producer = report['cases']
    raw_identity = (raw['output_identity'], raw['quality'], raw['issued_vectors'])
    assert key not in raw_controls or raw_controls[key] == raw_identity
    raw_controls[key] = raw_identity
    hist = {str(h):0 for h in range(7)}
    source_windows = metadata_visits = candidate_checks = 0
    details = []
    for layer in producer['layers']:
        local_hist = {str(h):0 for h in range(7)}
        local_windows = local_cells = 0
        for batch in layer['source_batches']:
            for stripe in batch['stripes']:
                selection = stripe['statistics'].get('selection')
                if selection is None:
                    continue
                for h,v in selection['selected_headroom_histogram'].items():
                    local_hist[h] += v
                local_windows += selection['source_windows']
                local_cells += selection['producer_cells_in_patch_grid']
        for h,v in local_hist.items():
            hist[h] += v
        source_windows += local_windows
        metadata_visits += local_cells
        candidate_checks += sum((int(h)+1)*v for h,v in local_hist.items())
        _,c,height,width = layer['input_shape']
        details.append(dict(layer=layer['layer'],input_shape=layer['input_shape'],work=layer['work'],selected_headroom_histogram=local_hist,source_windows=local_windows,producer_cells_in_patch_grid=local_cells,distinct_input_pixel128_cells=((c+127)//128)*height*width,distinct_input_values=c*height*width))
    observer = report['settings']['observer']
    p = report['settings']['tolerance_bits']
    label = 'fixed-h6' if observer == 'fixed' else observer+'-p'+str(p)
    rows.append(dict(report=str(path.relative_to(root)),crop=report['crop'],variant=label,observer=observer,tolerance_bits=p,quality=producer['quality'],output_identity=producer['output_identity'],issued_vectors=producer['issued_vectors'],two_product_rows=producer['two_product_rows'],logical_lhs_bytes=256*producer['issued_vectors'],logical_result_bytes=512*producer['issued_vectors'],selected_headroom_histogram=hist,source_windows=source_windows,producer_cells_in_patch_grid=metadata_visits,selected_candidate_checks=candidate_checks,layers=details,maximum_rss_kib=report['maximum_rss_kib']))
assert len(rows) == 15
for path in [*sorted((root/'results').glob('cpu-sana-h*-quality*-20261206/report.json')), root/'results/cpu-sana-source-stats128-20261206/report.json']:
    report=json.loads(path.read_text());key=(report['crop']['index'],report['crop']['latent_size']);raw=report['cases'][1];producer=report['cases'][2]
    assert raw_controls[key] == (raw['output_identity'],raw['quality'],raw['issued_vectors'])
    label='fixed-h'+str(report['settings'].get('headroom',6))
    if any((r['crop']['index'],r['crop']['latent_size']) == key and r['variant'] == label for r in rows):
        continue
    rows.append(dict(report=str(path.relative_to(root)),crop=report['crop'],variant=label,observer='fixed',quality=producer['quality'],output_identity=producer['output_identity'],issued_vectors=producer['issued_vectors'],two_product_rows=producer['two_product_rows']))
for key,(identity,quality,vectors) in raw_controls.items():
    crop=next(r['crop'] for r in rows if (r['crop']['index'],r['crop']['latent_size']) == key)
    rows.append(dict(crop=crop,variant='raw-post8',observer='raw',quality=quality,output_identity=identity,issued_vectors=vectors))
for row in rows:
    peers=[r for r in rows if r['crop'] == row['crop']]
    base=next((r for r in peers if r['variant']=='fixed-h6'),None)
    row['vector_reduction_from_h6']=1-row['issued_vectors']/base['issued_vectors'] if base else None
    row['dominated_on_vectors_and_image_mse']=any(r['issued_vectors'] <= row['issued_vectors'] and r['quality']['image_mse'] <= row['quality']['image_mse'] and (r['issued_vectors'] < row['issued_vectors'] or r['quality']['image_mse'] < row['quality']['image_mse']) for r in peers)
    row['dominating_variants']=[r['variant'] for r in peers if r['issued_vectors'] <= row['issued_vectors'] and r['quality']['image_mse'] <= row['quality']['image_mse'] and (r['issued_vectors'] < row['issued_vectors'] or r['quality']['image_mse'] < row['quality']['image_mse'])]
print(json.dumps(dict(status='complete',rows=rows,limitations=['Observed vector/image-MSE frontier only; frontend/observer/memory/physical transaction costs omitted, so this is not an energy frontier.', 'Two reused latent conditions and two cropped resolutions; decoder only, six modified convolutions, not full-generation quality or FID.', 'Producer metadata counts include repeated overlapping patch-grid visits; distinct input-cell counts are geometric inventory, not physical access counts.']),indent=2))
