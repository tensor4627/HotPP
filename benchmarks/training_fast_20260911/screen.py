"""Controlled complete-update screening on the real variable-size GaN data."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics
import time
import traceback

import torch
from probe import setup, data_batch, fresh, BASE, DATA, save, PROPS, error
from hotpp.data.ptdata import PtData
from hotpp.model.model_interface import LitAtomicModule
from hotpp.training import TrainingRuntime

parser = argparse.ArgumentParser()
parser.add_argument('--batch', type=int, default=16)
parser.add_argument('--repeat', type=int, default=0)
parser.add_argument('--checkpoint')
parser.add_argument('--method', choices=['ewald', 'pme'])
parser.add_argument('--variant-source', nargs='*', default=[])
parser.add_argument('--modes', nargs='+', default=['eager','layout','fused','compile','compile_graph','tf32','bf16'])
args = parser.parse_args()
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model, config = setup(method=args.method)
if args.checkpoint:
    calibrated = torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(calibrated.state_dict(),strict=True)
model = model.cuda()
dataset = PtData(str(BASE/'train_with_cells.pt' if args.method else DATA/'train.pt'))
inputs = data_batch(args.batch, device='cuda', dataset=dataset)
reference = copy.deepcopy(model).double()
truth = {k:v.double() if v.is_floating_point() else v for k,v in inputs.items()}
reference_module = LitAtomicModule(reference, copy.deepcopy(config))
reference(fresh(truth), PROPS, True)
truth = fresh(truth)
reference(truth, PROPS, True)
expected = reference_module.loss_calculator.get_loss(truth)
expected.backward()
expected_grads = {k:p.grad.detach().clone() for k,p in reference.named_parameters() if p.grad is not None}
del reference_module, reference
results = dict(batch=args.batch, repeat=args.repeat, atoms=len(inputs['coordinate']), edges=len(inputs['idx_i']),
               model_parameters=sum(p.numel() for p in model.parameters()), torch=torch.__version__,
               gpu=torch.cuda.get_device_name(), checkpoint=args.checkpoint, method=args.method,
               source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   [BASE/'screen.py',BASE/'probe.py',BASE.parents[1]/'hotpp/training.py',BASE.parents[1]/'hotpp/training_long_range.py',BASE.parents[1]/'hotpp/training_pme.py',BASE.parents[1]/'hotpp/model/model_interface.py']
                   + [Path(path) for path in args.variant_source]},rows=[])
outname = f'screen_{args.method+"_" if args.method else ""}b{args.batch}_r{args.repeat}.json'

for mode in args.modes:
    row = dict(mode=mode)
    try:
        torch.set_float32_matmul_precision('high' if mode == 'tf32' else 'highest')
        torch.backends.cuda.matmul.allow_tf32 = mode == 'tf32'
        candidate = copy.deepcopy(model)
        candidate.zero_grad(set_to_none=True)
        cfg = copy.deepcopy(config)
        cfg['Train']['Optimizer']['implementation'] = 'auto' if mode in ('eager','layout','compile_auto') else 'fused'
        module = LitAtomicModule(candidate, cfg)
        optimizer = module.get_optimizer()
        functional = mode not in ('eager','fused')
        runtime = None
        started = time.perf_counter()
        if functional:
            runtime = TrainingRuntime(candidate, PROPS, module.loss_calculator,
                mode='layout' if mode in ('layout','lr_layout') else 'functional' if mode == 'lr_functional' else 'compile',
                long_range=mode.startswith('lr_'),
                compile_mode='reduce-overhead' if mode == 'compile_graph' else 'default')
        def loss_call(batch):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=mode == 'bf16'):
                if runtime is not None: return runtime(batch)[0]
                data = fresh(batch)
                candidate(data, PROPS, True)
                module.last_predictions = {p+'_p':data[p+'_p'].detach() for p in PROPS}
                return module.loss_calculator.get_loss(data)
        actual = loss_call(inputs)
        actual.backward()
        torch.cuda.synchronize()
        row['setup_s'] = time.perf_counter()-started
        row['loss_error_vs_fp64'] = error(actual, expected)
        predictions = runtime.last_predictions if runtime is not None else module.last_predictions
        row['predictions_vs_fp64'] = {p:error(predictions[p+'_p'],truth[p+'_p']) for p in PROPS}
        row['gradients_vs_fp64'] = {k:error(p.grad, expected_grads[k]) for k,p in candidate.named_parameters() if k in expected_grads}
        row['gradient_gate'] = True
        try:
            torch.testing.assert_close(actual.double(), expected, atol=1e-4, rtol=1e-4)
            for prop in PROPS:
                divisor = inputs['n_atoms'].reshape((-1,)+(1,)*(predictions[prop+'_p'].ndim-1)) if prop != 'forces' else 1
                torch.testing.assert_close(predictions[prop+'_p'].double()/divisor,truth[prop+'_p']/divisor,atol=1e-4,rtol=1e-3)
            for k,p in candidate.named_parameters():
                if k in expected_grads:
                    torch.testing.assert_close(p.grad.double(), expected_grads[k], atol=2e-5, rtol=3e-3)
        except AssertionError as exc:
            row['gradient_gate'] = False
            row['gradient_gate_error'] = str(exc)
        def step(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_call(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(candidate.parameters(), 10.)
            optimizer.step()
            return loss
        for _ in range(20): step(inputs)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        windows = []
        for _ in range(3):
            started = time.perf_counter()
            for _ in range(40): step(inputs)
            torch.cuda.synchronize()
            windows.append((time.perf_counter()-started)*1000/40)
        row.update(windows_ms=windows, median_ms=statistics.median(windows),
                   peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
        # Same optimizer updates, new actual batch shapes: expose recompilation.
        dynamic_times = []
        for offset in (args.batch, args.batch*2, args.batch*3):
            changed = data_batch(args.batch, start=offset, device='cuda', dataset=dataset)
            torch.cuda.synchronize()
            started = time.perf_counter()
            loss = step(changed)
            torch.cuda.synchronize()
            dynamic_times.append(dict(atoms=len(changed['coordinate']), edges=len(changed['idx_i']),
                                     seconds=time.perf_counter()-started, loss=float(loss.detach())))
        row['changed_batches'] = dynamic_times
    except Exception as exc:
        row.update(error=str(exc), traceback=traceback.format_exc())
    results['rows'].append(row)
    results['compiler_counters'] = {key:dict(value) for key,value in torch._dynamo.utils.counters.items()}
    save(outname, results)
    print(json.dumps({k:v for k,v in row.items() if k not in ('gradients_vs_fp64','traceback','gradient_gate_error')}), flush=True)
