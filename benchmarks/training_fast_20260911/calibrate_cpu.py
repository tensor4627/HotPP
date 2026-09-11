"""Create a nontrivial short-range state for stricter precision/gradient gates."""
import json
import time
import torch
from probe import setup, BASE, DATA, PROPS
from hotpp.data.ptdata import PtData
from hotpp.data.utils import atoms_collate_fn
from hotpp.model.model_interface import LitAtomicModule
from hotpp.training import TrainingRuntime

model, config = setup()
assert next(model.parameters()).device.type == 'cpu'
module = LitAtomicModule(model,config)
optimizer = module.get_optimizer()
runtime = TrainingRuntime(model,PROPS,module.loss_calculator,mode='layout')
dataset = PtData(str(DATA/'train.pt'))
generator = torch.Generator().manual_seed(20260913)
order = torch.randperm(len(dataset),generator=generator).tolist()
started = time.perf_counter()
history = []
for step in range(512):
    ids = order[4*step:4*step+4]
    data = atoms_collate_fn([dataset[i] for i in ids])
    optimizer.zero_grad(set_to_none=True)
    loss,_ = runtime(data)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
    for group in optimizer.param_groups: group['lr'] = 1e-3*min(1.,(step+1)/100)
    optimizer.step()
    assert torch.isfinite(loss)
    if (step+1) % 64 == 0:
        row = dict(step=step+1,loss=float(loss.detach()),force_max=float(runtime.last_predictions['forces_p'].abs().max()),elapsed_s=time.perf_counter()-started)
        history.append(row)
        print(json.dumps(row),flush=True)
torch.save(model,BASE/'calibration_short_range.pt')
(BASE/'calibration_cpu.json').write_text(json.dumps(dict(history=history,steps=512,batch=4,
    purpose='train-only calibration state for numerical stress tests; not model selection or a production accuracy claim'),indent=2)+'\n')
