"""CPU-only audit of original PME grids and groups in shuffled training batches."""
from collections import Counter
import json
import torch
from probe import BASE, setup
from hotpp.data.ptdata import PtData
from hotpp.model.pme import compute_mesh_size

model, _ = setup(method='pme')
source = model.models['main'].lr_model
dataset = PtData(str(BASE/'train_with_cells.pt'))
grids = [tuple(compute_mesh_size(item['cell'][0], float(source.grid_space),
    source.explicit_grid_size, source.mesh_strategy, source.smooth_primes).tolist()) for item in dataset]
order = torch.randperm(len(grids), generator=torch.Generator().manual_seed(20260912)).tolist()
groups = Counter(len(set(grids[i] for i in order[start:start+16])) for start in range(0,len(order),16))
report = dict(frames=len(dataset), grid_space=float(source.grid_space), order=source.interpolation_order,
    unique_grids={str(k):v for k,v in Counter(grids).most_common()}, groups_per_batch16=dict(groups))
(BASE/'pme_mesh_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
