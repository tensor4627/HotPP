"""Separate compiler backend and returned energy component diagnostics."""
import copy
import json
import torch
from probe import BASE, setup, data_batch, fresh, PROPS
from hotpp.data.ptdata import PtData
from hotpp.model.model_interface import LitAtomicModule
from hotpp.training import TrainingRuntime, _compiler_source_location_compat

torch.set_float32_matmul_precision('highest')
model, config = setup(method='pme')
model.load_state_dict(torch.load(BASE/'train_pme_eager5/best.pt',weights_only=False,map_location='cpu').state_dict())
model = model.cuda()
loss_fn = LitAtomicModule(model,config).loss_calculator
data = data_batch(4,device='cuda',dataset=PtData(str(BASE/'train_with_cells.pt')))
truth = fresh(data)
model(truth,PROPS,True)
print(json.dumps(dict(energy=truth['energy_p'].detach().tolist(),lr=truth['energy_lr'].detach().tolist(),
    atoms=data['n_atoms'].tolist(),bias=model.models['main'].readout_layer.output_layer.bias.detach().tolist())),flush=True)
results = []
for backend in ('aot_eager','inductor'):
    candidate = copy.deepcopy(model)
    candidate.zero_grad(set_to_none=True)
    runtime = TrainingRuntime(candidate,PROPS,loss_fn,mode='functional',long_range=True)
    _compiler_source_location_compat()
    options = {'inplace_buffers':False} if backend == 'inductor' else None
    runtime.kernel = torch.compile(runtime.kernel,backend=backend,dynamic=True,fullgraph=True,options=options)
    loss,_ = runtime(data)
    row = dict(backend=backend,options=options,energy=runtime.last_predictions['energy_p'].tolist(),loss=float(loss.detach()),
        groups=[dict(shape=mesh.shape,ids=ids.tolist(),atoms=len(atom_ids)) for mesh,ids,atom_ids,_ in runtime.long_range[0].plan[1]])
    loss.backward()
    row['bias_gradient'] = candidate.models['main'].readout_layer.output_layer.bias.grad.tolist()
    print(json.dumps(row),flush=True)
    results.append(row)
    (BASE/'pme_aux_probe.json').write_text(json.dumps(results,indent=2)+'\n')
