"""Diagnose PME compilation against exact same-weight eager predictions."""
import copy
import json
import torch
from probe import BASE, setup, data_batch, fresh, PROPS
from hotpp.data.ptdata import PtData
from hotpp.model.model_interface import LitAtomicModule
from hotpp.training import TrainingRuntime

torch.set_float32_matmul_precision('highest')
model, config = setup(method='pme')
model.load_state_dict(torch.load(BASE/'train_pme_eager5/best.pt',weights_only=False,map_location='cpu').state_dict())
model = model.cuda()
loss_fn = LitAtomicModule(model,config).loss_calculator
data = data_batch(4,device='cuda',dataset=PtData(str(BASE/'train_with_cells.pt')))
results = []
for mode in ('reference','functional','compile'):
    candidate = copy.deepcopy(model)
    candidate.zero_grad(set_to_none=True)
    if mode == 'reference':
        batch = fresh(data)
        candidate(batch,PROPS,True)
        loss = loss_fn.get_loss(batch)
        pred = {p+'_p':batch[p+'_p'] for p in PROPS}
    else:
        runtime = TrainingRuntime(candidate,PROPS,loss_fn,mode=mode,long_range=True)
        loss,_ = runtime(data)
        pred = runtime.last_predictions
    row = dict(mode=mode,energy_before_backward=pred['energy_p'].detach().cpu().tolist(),loss=float(loss.detach()),
        force_norm=float(pred['forces_p'].norm()),virial_norm=float(pred['virial_p'].norm()))
    loss.backward()
    row['energy_after_backward'] = pred['energy_p'].detach().cpu().tolist()
    row['bias_gradient'] = candidate.models['main'].readout_layer.output_layer.bias.grad.cpu().tolist()
    results.append(row)
    (BASE/'pme_debug.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(row),flush=True)
