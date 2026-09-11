"""Complete-update data pipeline comparison with one compiled kernel."""
import copy
import json
import statistics
import time
import torch
from torch.utils.data import DataLoader
from hotpp.data.ptdata import PtData
from hotpp.data.utils import atoms_collate_fn
from hotpp.model.model_interface import LitAtomicModule
from hotpp.training import TrainingRuntime
from loader_probe import BatchGather, unwrap
from probe import setup, DATA, save, PROPS

torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
model, config = setup()
model = model.cuda()
initial = copy.deepcopy(model.state_dict())
config['Train']['Optimizer']['implementation'] = 'fused'
module = LitAtomicModule(model, config)
runtime = TrainingRuntime(model, PROPS, module.loss_calculator, mode='compile')
dataset = PtData(str(DATA/'train.pt'))
rows = []
for cache, pin in [('ordinary',False),('ordinary',True),('cpu',False),('cuda',False),('ordinary',False)]:
    source = dataset if cache == 'ordinary' else BatchGather(dataset,cache)
    if cache != 'ordinary':
        indices = [3, 82, 3, 1700]
        expected = atoms_collate_fn([dataset[i] for i in indices])
        actual = source.__getitems__(indices)[0]
        for key, value in expected.items():
            torch.testing.assert_close(actual[key].cpu(), value, atol=0, rtol=0)
    loader = DataLoader(source,batch_size=16,shuffle=True,generator=torch.Generator().manual_seed(20260912),
        num_workers=0,pin_memory=pin,collate_fn=atoms_collate_fn if cache=='ordinary' else unwrap)
    model.load_state_dict(initial)
    optimizer = module.get_optimizer()
    windows = []
    for epoch in range(4):
        torch.cuda.synchronize(); started = time.perf_counter()
        for batch in loader:
            batch = {key:value.to('cuda',non_blocking=pin) for key,value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss,_ = runtime(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
            optimizer.step()
        torch.cuda.synchronize()
        windows.append(time.perf_counter()-started)
    row = dict(cache=cache,pin=pin,epoch_seconds=windows,median_ms=statistics.median(windows[1:])*1000/len(loader),
        final_loss=float(loss.detach()),allocated_MiB=torch.cuda.memory_allocated()/2**20)
    rows.append(row); save('pipeline_screen.json',rows); print(json.dumps(row),flush=True)
