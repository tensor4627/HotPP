"""Compare ordinary PtData loading and batch-gather prototypes."""
import json
import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from hotpp.data.ptdata import PtData
from hotpp.data.utils import atoms_collate_fn
from probe import DATA, BASE, save


class BatchGather(Dataset):
    def __init__(self, dataset, device='cpu'):
        self.device = torch.device(device)
        self.counts = dataset.collect_data['n_atoms'].cpu().numpy()
        self.edges = dataset.collect_data['n_edges'].cpu().numpy()
        self.length = len(dataset)
        self.selected = None if dataset.indices is None else np.asarray(dataset.indices)
        self.node_offsets = dataset.collated_number['coordinate'].cpu().numpy()
        self.edge_offsets = dataset.collated_number['idx_i'].cpu().numpy()
        self.data = {key:value.to(device) for key,value in dataset.collect_data.items()}
        self.categories = {}
        for key, offsets in dataset.collated_number.items():
            counts = offsets.diff().cpu().numpy()
            if np.array_equal(counts, self.counts): self.categories[key] = 'atom'
            elif np.array_equal(counts, self.edges): self.categories[key] = 'edge'
            elif np.all(counts == 1): self.categories[key] = 'structure'
            else: raise ValueError('unsupported field '+key)

    def __len__(self): return self.length

    def __getitem__(self, index): return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        ids = np.asarray(indices)
        if self.selected is not None: ids = self.selected[ids]
        counts, edges = self.counts[ids], self.edges[ids]
        starts = np.cumsum(counts)-counts
        atom_ids = np.concatenate([np.arange(self.node_offsets[i], self.node_offsets[i+1]) for i in ids])
        edge_ids = np.concatenate([np.arange(self.edge_offsets[i], self.edge_offsets[i+1]) for i in ids])
        indexes = {name:torch.as_tensor(value,device=self.device) for name,value in dict(atom=atom_ids,edge=edge_ids,structure=ids).items()}
        output = {key:value.index_select(0,indexes[self.categories[key]]) for key,value in self.data.items()}
        shifts = torch.as_tensor(np.repeat(starts,edges),device=self.device)
        output['idx_i'] = output['idx_i']+shifts
        output['idx_j'] = output['idx_j']+shifts
        output['batch'] = torch.as_tensor(np.repeat(np.arange(len(ids)),counts),device=self.device)
        output['n_batch'] = torch.tensor(len(ids),device=self.device)
        output['n_dim'] = torch.tensor(output['coordinate'].shape[1],device=self.device)
        return [output]


def unwrap(items): return items[0]

def main():
    torch.set_num_threads(1)
    dataset = PtData(str(DATA/'train.pt'))
    candidate = BatchGather(dataset)
    for ids in ([0,13,81,312], [500,3,1300], [2,2,130]):
        expected = atoms_collate_fn([dataset[i] for i in ids])
        actual = candidate.__getitems__(ids)[0]
        for key,value in expected.items(): torch.testing.assert_close(actual[key],value,atol=0,rtol=0)
    results = []
    for mode in ('ordinary','gather'):
        for workers in (0,2,4):
            loader = DataLoader(dataset if mode == 'ordinary' else candidate, batch_size=16, shuffle=False,
                                collate_fn=atoms_collate_fn if mode == 'ordinary' else unwrap,
                                num_workers=workers,persistent_workers=workers>0,pin_memory=False)
            times = []
            for _ in range(3):
                started = time.perf_counter()
                batches = sum(1 for data in loader)
                times.append(time.perf_counter()-started)
            row = dict(mode=mode,workers=workers,batches=batches,epoch_seconds=times)
            results.append(row)
            save('loader_cpu.json',results)
            print(json.dumps(row),flush=True)

if __name__ == '__main__': main()
