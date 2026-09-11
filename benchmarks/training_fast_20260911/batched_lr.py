"""Experimental batched multipole kernels; all geometry remains differentiable."""
import math
from collections import OrderedDict, defaultdict
import torch
from torch import nn
from hotpp.model.ewald import Ewald
from hotpp.model.pme import DifferentiablePME, compute_mesh_size, InterpolationMethod


def geometry(cell):
    a, b, c = cell.unbind(-2)
    bc = torch.linalg.cross(b, c)
    determinant = (a * bc).sum(-1)
    inverse = torch.stack((bc, torch.linalg.cross(c, a), torch.linalg.cross(a, b)), dim=-1)
    return inverse / determinant[:, None, None], determinant.abs()


class Mesh(nn.Module):
    def __init__(self, source, shape, device, dtype):
        super().__init__()
        self.shape = shape
        self.size = math.prod(shape)
        self.order = source.interpolation_order
        self.register_buffer('grid', torch.tensor(shape, device=device))
        self.register_buffer('shifts', torch.cartesian_prod(*[torch.arange(self.order, device=device)]*3).T)
        axes = [torch.fft.fftfreq(n, d=1/n, dtype=dtype, device=device) for n in shape[:2]]
        axes.append(torch.fft.rfftfreq(shape[2], d=1/shape[2], dtype=dtype, device=device))
        self.register_buffer('frequencies', torch.stack(torch.meshgrid(*axes, indexing='ij'), -1))
        source.grid_size = self.grid
        influence = source._compute_influence_factor(*axes) if source.apply_influence_correction else torch.ones(tuple(len(axis) for axis in axes), device=device, dtype=dtype)
        self.register_buffer('influence', influence)
        multiplicity = torch.full_like(axes[-1], 2)
        multiplicity[0] = 1
        if shape[-1] % 2 == 0: multiplicity[-1] = 1
        self.register_buffer('multiplicity', multiplicity)
        self.interpolator = InterpolationMethod('PME', self.order)
        self.interpolator.newer(self.grid)

    def forward(self, positions, cell, atom_batch, q, d, alpha, norm, self_interaction):
        inverse, volume = geometry(cell)
        per_atom_inverse = inverse[atom_batch]
        relative = torch.bmm(positions[:, None, :], per_atom_inverse).squeeze(1) * self.grid
        index = (torch.floor(relative) if self.order % 2 == 0 else torch.round(relative)).long()
        offsets = relative - (index+.5 if self.order % 2 == 0 else index)
        weights, gradients = self.interpolator._compute_1d_weights(offsets, int(d is not None))
        sx, sy, sz = self.shifts.unbind(0)
        wx, wy, wz = weights[sx,:,0], weights[sy,:,1], weights[sz,:,2]
        values = wx*wy*wz*q if q is not None else torch.zeros_like(wx)
        if d is not None:
            fractional = torch.bmm(d[:,None,:], per_atom_inverse).squeeze(1) * self.grid
            values = (values + fractional[:,0]*gradients[sx,:,0]*wy*wz
                      + fractional[:,1]*wx*gradients[sy,:,1]*wz
                      + fractional[:,2]*wx*wy*gradients[sz,:,2])
        shift = 1-(self.order+1)//2
        ix = (index[:,0]+sx[:,None]+shift) % self.shape[0]
        iy = (index[:,1]+sy[:,None]+shift) % self.shape[1]
        iz = (index[:,2]+sz[:,None]+shift) % self.shape[2]
        flat = atom_batch[None]*self.size+(ix*self.shape[1]+iy)*self.shape[2]+iz
        density = positions.new_zeros(cell.shape[0]*self.size).scatter_add(0, flat.reshape(-1), values.reshape(-1)).reshape((cell.shape[0],)+self.shape)
        spectrum = torch.fft.rfftn(density, dim=(-3,-2,-1))
        waves = 2*torch.pi*torch.einsum('xyzk,bjk->bxyzj', self.frequencies, inverse)
        k2 = waves.square().sum(-1)
        safe = torch.where(k2 == 0, torch.ones_like(k2), k2)
        green = 4*torch.pi*torch.exp(-safe/(4*alpha**2))/safe*self.influence
        green = torch.where(k2 == 0, torch.zeros_like(green), green)
        energy = .5*((spectrum.real.square()+spectrum.imag.square())*green*self.multiplicity).sum((-3,-2,-1), dtype=torch.float64)/volume
        if self_interaction:
            if q is not None:
                energy = energy-alpha/math.sqrt(torch.pi)*torch.zeros_like(energy).index_add(0, atom_batch, q.square().double())
            if d is not None:
                energy = energy-2*alpha**3/(3*math.sqrt(torch.pi))*torch.zeros_like(energy).index_add(0, atom_batch, d.square().sum(-1).double())
        return energy*norm


class BatchedLongRange(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.meshes = OrderedDict()
        self.plan = None

    def prepare(self, batch):
        counts = batch['n_atoms'].detach().cpu().tolist()
        cells = batch['cell'].detach().cpu()
        device, dtype = batch['coordinate'].device, batch['coordinate'].dtype
        key = (tuple(counts), tuple(cells.reshape(-1).tolist()), device, dtype)
        if self.plan is not None and self.plan[0] == key: return
        if type(self.source) is DifferentiablePME:
            by_shape = defaultdict(list)
            for index, cell in enumerate(cells):
                shape = tuple(compute_mesh_size(cell, float(self.source.grid_space), explicit_grid_size=self.source.explicit_grid_size,
                                               strategy=self.source.mesh_strategy, smooth_primes=self.source.smooth_primes).tolist())
                by_shape[shape].append(index)
            offsets = [0]
            for count in counts: offsets.append(offsets[-1]+count)
            groups = []
            for shape, ids in by_shape.items():
                mesh_key = (shape, device, dtype)
                if mesh_key not in self.meshes:
                    self.meshes[mesh_key] = Mesh(self.source, shape, device, dtype)
                    if len(self.meshes) > 32: self.meshes.popitem(last=False)
                atom_ids, local_batch = [], []
                for local, global_id in enumerate(ids):
                    atom_ids.extend(range(offsets[global_id], offsets[global_id+1]))
                    local_batch.extend([local]*counts[global_id])
                groups.append((self.meshes[mesh_key], torch.tensor(ids,device=device), torch.tensor(atom_ids,device=device), torch.tensor(local_batch,device=device)))
            self.plan = key, groups
        elif type(self.source) is Ewald:
            if self.source.exponent != 1: raise ValueError('exponent must be 1')
            indices = []
            for cell in cells:
                grid = self.source._integer_wave_grid(cell, 'cpu')
                leading = grid.gather(1, (grid != 0).long().argmax(1)[:,None]).squeeze(1)
                indices.append(grid[leading > 0])
            max_k = max(len(item) for item in indices)
            waves = torch.zeros((len(counts),max_k,3),device=device,dtype=dtype)
            for index, grid in enumerate(indices): waves[index,:len(grid)] = grid.to(device=device,dtype=dtype)
            max_n = max(counts)
            slots = torch.cat([torch.arange(count,device=device)+index*max_n for index,count in enumerate(counts)])
            self.plan = key, (waves,slots,max_n)
        else:
            raise TypeError('Only Ewald/PME supported')

    def forward(self, data):
        if self.plan is None: raise RuntimeError('prepare(batch) before derivatives')
        positions, cell = data['coordinate'], data['cell']
        q, d = data.get('charge_p'), data.get('dipole_pme_p')
        if type(self.source) is DifferentiablePME:
            total = torch.zeros(cell.shape[0],device=positions.device,dtype=torch.float64)
            for mesh, ids, atom_ids, local_batch in self.plan[1]:
                values = mesh(positions[atom_ids],cell[ids],local_batch,None if q is None else q[atom_ids],
                              None if d is None else d[atom_ids],self.source.alpha,self.source.norm_factor,self.source.self_interaction)
                total = total.index_add(0,ids,values)
            return total
        indices, slots, max_n = self.plan[1]
        inverse, volume = geometry(cell)
        waves = 2*torch.pi*torch.bmm(indices,inverse.transpose(-2,-1))
        k2 = waves.square().sum(-1)
        valid = (k2 > 0) & (k2 <= self.source.k_sq_max)
        safe = torch.where(valid,k2,torch.ones_like(k2))
        kernel = torch.where(valid,2*torch.exp(-self.source.sigma**2*safe/2)/safe/volume[:,None],torch.zeros_like(k2))
        def pad(tensor):
            shape = (cell.shape[0]*max_n,)+tensor.shape[1:]
            return tensor.new_zeros(shape).index_add(0,slots,tensor).reshape((cell.shape[0],max_n)+tensor.shape[1:])
        phase = torch.bmm(pad(positions),waves.transpose(-2,-1))
        cosine, sine = phase.cos(), phase.sin()
        real, imag = torch.zeros_like(k2), torch.zeros_like(k2)
        self_energy = torch.zeros_like(volume,dtype=torch.float64)
        if q is not None:
            qp = pad(q)
            real = (qp[:,:,None]*cosine).sum(1)
            imag = (qp[:,:,None]*sine).sum(1)
            if self.source.self_interaction:
                self_energy = self_energy-qp.square().sum(1,dtype=torch.float64)/(self.source.sigma*(2*torch.pi)**1.5)
        if d is not None:
            dp = pad(d)
            projection = torch.bmm(dp,waves.transpose(-2,-1))
            real = real-(projection*sine).sum(1)
            imag = imag+(projection*cosine).sum(1)
            if self.source.self_interaction:
                self_energy = self_energy-dp.square().sum((1,2),dtype=torch.float64)/(3*self.source.sigma**3*(2*torch.pi)**1.5)
        return ((kernel*(real.square()+imag.square())).sum(1,dtype=torch.float64)+self_energy)*self.source.norm_factor
