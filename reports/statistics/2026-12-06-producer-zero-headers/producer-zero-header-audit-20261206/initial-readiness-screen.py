"""Readiness preflight from existing sources, no weights or receiving products."""
import json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path.cwd()/"scripts"))
from producer_grid import quantize
from producer_grid_stripes import grid_stripe
from producer_exact_winograd import tile_major
from producer_coordinate_stream import prepare_headers
from array_evidence_audit import digest

torch.set_num_threads(2);torch.set_num_interop_threads(1)
parent=Path("results/producer-exact-winograd-v3-20261205/report.json")
source=json.loads(parent.read_text());rows=[]
for op in source["operators"]:
    path=Path(op["source_arrays"]);assert digest(path)==op["source_arrays_sha256"]
    with np.load(path,allow_pickle=False) as data:patches=data["patches"]
    grid=quantize(torch.from_numpy(patches),group=128,spatial=1,bits=8)
    cells=grid.codes.reshape(len(patches),-1,128,6,6).ne(0).any(2).numpy()
    entry=dict(capture=op["capture"],layer=op["layer"],empty_producer_cells=int((~cells).sum()),producer_cells=cells.size,groups=[])
    for first in range(0,grid.shape[1],256):
        stripe=grid_stripe(grid,first);windows=stripe.windows(0,4*len(patches),tile=2,padding=0)
        codes=tile_major(windows.codes.numpy(),len(patches));exponents=tile_major(windows.exponents.numpy(),len(patches))
        expected=prepare_headers(codes,exponents,channels=stripe.shape[1])
        naive=np.maximum(exponents.min((1,2,3)),exponents.max((1,2,3))-6)
        different=naive!=expected.common_exponents
        entry["groups"].append(dict(first_channel=first,windows=len(codes),metadata_only_common_different=int(different.sum()),largest_common_step_increase_bits=int((naive-expected.common_exponents).max(initial=0)),old_code_scan_values=expected.source_values_examined,metadata_cells=expected.source_scale_cells_examined))
    rows.append(entry)
print(json.dumps(dict(status="complete",scope="existing frozen48 source patches; no model/weights/products, metadata-only readiness contrast, not final quality",source_report=str(parent),source_sha256=digest(parent),operators=rows,summary=dict(empty_cells=sum(r["empty_producer_cells"] for r in rows),cells=sum(r["producer_cells"] for r in rows),different_common_headers=sum(g["metadata_only_common_different"] for r in rows for g in r["groups"]),common_headers=sum(g["windows"] for r in rows for g in r["groups"]),original_code_values_scanned=sum(g["old_code_scan_values"] for r in rows for g in r["groups"]))),indent=2))
