"""Training acceleration exploration; never uses validation data for gradients."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import yaml
from hotpp.entrypoints.train import DefaultPara, update_dict, get_model
from hotpp.utils import EnvPara
from hotpp.data.ptdata import PtData
from hotpp.data.utils import atoms_collate_fn
from hotpp.inference import _make_inference_variant
from hotpp.loss import MissingValueLoss

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('HOTPP_TRAIN_DATA', '/mnt/d/data/software/pydyn/benchmarks/hotpp_gan_nep_like_20260906/data'))
PROPS = ['energy', 'forces', 'virial']

def save(name, result):
    (BASE / name).write_text(json.dumps(result, indent=2) + '\n')

def setup(dtype=torch.float32, method=None):
    torch.set_num_threads(1)
    torch.manual_seed(20260911)
    EnvPara.FLOAT_PRECISION = dtype
    EnvPara.ELEMENTS = [7, 31]
    EnvPara.ELEMENT_MODE = 'none'
    EnvPara.CONV_MODE = 'node_j'
    EnvPara.EDGE_UPDATE_MODE = 'no_update'
    EnvPara.SHARE_RADIAL_PARA = False
    config = update_dict(copy.deepcopy(DefaultPara), yaml.safe_load((BASE / 'input.yaml').read_text()))
    config.update(device='cpu', seed=20260911)
    meta = yaml.safe_load((BASE / 'metadata.yaml').read_text())
    if method is not None:
        config['Model']['longRange'] = dict(method=method, targetProp=['charge', 'dipole'])
    model = get_model(config, meta['elements'], meta['mean'], meta['ground_energy'], meta['std'], meta['nNeighbor']).to(dtype)
    model.register_buffer('cutoff', torch.tensor(5., dtype=dtype))
    model.register_buffer('all_elements', torch.tensor([7, 31]))
    return model, config

def data_batch(n=4, start=0, dtype=torch.float32, device='cpu', dataset=None):
    dataset = dataset if dataset is not None else PtData(str(DATA / 'train.pt'))
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(73))[start:start+n].tolist()
    result = atoms_collate_fn([dataset[i] for i in indices])
    return {key: val.to(device=device, dtype=dtype if val.is_floating_point() else val.dtype)
            for key, val in result.items()}

def fresh(batch):
    return {key: value.detach().clone() for key, value in batch.items()}

class FunctionalTraining(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def energy(self, coordinate, scaling, inputs):
        data = dict(inputs)
        data['coordinate'] = torch.matmul(coordinate[:, None, :], scaling[data['batch']]).squeeze(1)
        data['offset'] = torch.matmul(inputs['offset'][:, None, :], scaling[data['batch'][data['idx_i']]]).squeeze(1)
        if 'cell' in inputs:
            data['cell'] = inputs['cell'] @ scaling
        output = self.model.calculate(data)
        site = output['site_energy']
        energy = torch.zeros(inputs['n_atoms'].shape[0], device=site.device, dtype=site.dtype).index_add(0, inputs['batch'], site)
        if 'energy_lr' in output:
            energy = energy + output['energy_lr']
            return site.sum()+output['energy_lr'].sum(), energy
        return site.sum(), energy

    def forward(self, batch):
        gradients, energy = torch.func.grad(self.energy, argnums=(0, 1), has_aux=True)(batch['coordinate'], batch['scaling'], batch)
        return dict(energy_p=energy, forces_p=-gradients[0], virial_p=-gradients[1])

def objective(model, batch, functional=False):
    data = fresh(batch)
    if functional:
        data.update(model(data))
    else:
        model(data, PROPS, True)
    loss = MissingValueLoss(dict(energy=.5, forces=1., virial=.2)).get_loss(data)
    return loss, data

def error(a, b):
    delta = (a.detach().double() - b.detach().double()).abs()
    return dict(max_abs=float(delta.max()), rel_l2=float(delta.norm()/b.detach().double().norm().clamp_min(1e-12)))

def inspect_data():
    output = {}
    for name in ('train', 'valid'):
        path = DATA / (name+'.pt')
        dataset = PtData(str(path))
        output[name] = dict(frames=len(dataset), meta=dataset.meta_data,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), keys=list(dataset[0]),
            atom_counts=dict(zip(*[v.tolist() for v in torch.unique(dataset.collect_data['n_atoms'], return_counts=True)])),
            min_edges=int(dataset.collect_data['n_edges'].min()), max_edges=int(dataset.collect_data['n_edges'].max()))
    save('data_audit.json', output)
    print(json.dumps(output), flush=True)

def probe(args):
    dtype = torch.float64 if args.device == 'cpu' else torch.float32
    model, _ = setup(dtype)
    model = model.to(args.device)
    batch = data_batch(args.batch, dtype=dtype, device=args.device)
    reference, pred = objective(model, batch)
    reference.backward()
    grads = {k: p.grad.detach().clone() for k,p in model.named_parameters() if p.grad is not None}
    results = dict(device=args.device, batch=args.batch, atoms=len(batch['coordinate']), edges=len(batch['idx_i']), routes=[])
    for mode in args.modes:
        row = dict(mode=mode)
        try:
            candidate = copy.deepcopy(model)
            candidate.zero_grad(set_to_none=True)
            if mode != 'eager':
                flags = {k:p.requires_grad for k,p in candidate.named_parameters()}
                candidate = _make_inference_variant(candidate).train()
                for key, param in candidate.named_parameters():
                    param.requires_grad_(flags[key])
            functional = 'func' in mode
            wrapper = FunctionalTraining(candidate) if functional else candidate
            if 'compile' in mode:
                wrapper = torch.compile(wrapper, dynamic=True, fullgraph=functional)
            started = time.perf_counter()
            actual, prediction = objective(wrapper, batch, functional)
            actual.backward()
            if args.device == 'cuda':
                torch.cuda.synchronize()
            row.update(setup_s=time.perf_counter()-started, loss=error(actual, reference),
                predictions={p:error(prediction[p+'_p'], pred[p+'_p']) for p in PROPS},
                gradients={k:error(p.grad, grads[k]) for k,p in candidate.named_parameters() if k in grads})
            assert all(p.grad is not None for k,p in candidate.named_parameters() if k in grads)
            row['max_gradient_relative_l2'] = max(v['rel_l2'] for v in row['gradients'].values())
            # Timings are exploratory only; final measurements are independently gated.
            times = []
            optimizer = torch.optim.AdamW(candidate.parameters(), lr=1e-4, amsgrad=True)
            for _ in range(8):
                optimizer.zero_grad(set_to_none=True)
                if args.device == 'cuda': torch.cuda.synchronize()
                started = time.perf_counter()
                loss, _ = objective(wrapper, batch, functional)
                loss.backward()
                optimizer.step()
                if args.device == 'cuda': torch.cuda.synchronize()
                times.append(1000*(time.perf_counter()-started))
            row['exploratory_step_ms'] = times
        except Exception as exc:
            row.update(error=str(exc), traceback=traceback.format_exc())
        results['routes'].append(row)
        save(f'probe_{args.device}_b{args.batch}.json', results)
        print(json.dumps({k:v for k,v in row.items() if k not in ('gradients','traceback')}), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--modes', nargs='+', default=['eager','layout','func'])
    parser.add_argument('--inspect', action='store_true')
    args = parser.parse_args()
    if args.inspect: inspect_data()
    else: probe(args)
