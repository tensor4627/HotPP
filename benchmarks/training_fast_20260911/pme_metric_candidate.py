"""Experimental PME reciprocal metric and compact mesh constants.

activate() substitutes only the mesh and PME formula in the opt-in runtime.
It preserves the original grid sizes, assignment order and influence policy.
"""
import math
from collections import OrderedDict
import torch
from torch import nn
from hotpp.model.pme import InterpolationMethod
from hotpp.training_long_range import geometry


class MetricMesh(nn.Module):
    def __init__(self, source, shape, device, dtype):
        super().__init__()
        self.shape = shape
        self.order = source.interpolation_order
        self.register_buffer('grid', torch.tensor(shape, device=device))
        if not hasattr(source, '_training_axis_cache'):
            source._training_axis_cache = OrderedDict()
            source._training_shifts = torch.cartesian_prod(*[torch.arange(self.order)]*3).T.contiguous().to(device)
        self.register_buffer('shifts', source._training_shifts)
        cache = source._training_axis_cache
        for axis, n in enumerate(shape):
            key = n, axis == 2, device, dtype
            if key not in cache:
                frequency = (torch.fft.rfftfreq if axis == 2 else torch.fft.fftfreq)(n, d=1/n, dtype=dtype)
                factor = source._sinc_pi(frequency/n).pow(float(self.order)).square() if source.apply_influence_correction else torch.ones_like(frequency)
                cache[key] = torch.stack((frequency, factor)).to(device)
                if len(cache) > 128:
                    cache.popitem(last=False)
            else:
                cache.move_to_end(key)
            self.register_buffer('axis_'+str(axis), cache[key][0])
            self.register_buffer('factor_'+str(axis), cache[key][1])
        self.influence_options = (source.influence_eps, source.influence_power, source.influence_max) if source.apply_influence_correction else (0., 1., None)
        multiplicity = torch.full((shape[2]//2+1,), 2, dtype=dtype)
        multiplicity[0] = 1
        if shape[2] % 2 == 0:
            multiplicity[-1] = 1
        self.register_buffer('multiplicity', multiplicity.to(device))
        self.interpolator = InterpolationMethod('PME', self.order)
        self.interpolator.newer(self.grid)

    @property
    def frequencies(self):
        return tuple(getattr(self, 'axis_'+str(i)) for i in range(3))

    @property
    def influence(self):
        return tuple(getattr(self, 'factor_'+str(i)) for i in range(3)) + self.influence_options

    def bind(self, batch):
        for name in ('grid', 'shifts', 'frequencies', 'influence', 'multiplicity'):
            batch['_pme_'+name] = getattr(self, name)
        batch['_pme_shape'] = self.grid.new_empty(()).expand(self.shape)

    def forward(self, positions, cell, atom_batch, q, d, alpha, norm, self_interaction):
        return pme_metric_energy(positions, cell, atom_batch, q, d, alpha, norm,
            self_interaction, self.grid, self.shifts, self.frequencies, self.influence,
            self.multiplicity, self.shape, self.interpolator)


def pme_metric_energy(positions, cell, atom_batch, q, d, alpha, norm, self_interaction,
                      grid, shifts, frequencies, influence, multiplicity, shape, interpolator):
    order = interpolator.interpolation_order
    size = math.prod(shape)
    inverse, volume = geometry(cell)
    per_atom_inverse = inverse[atom_batch]
    relative = torch.bmm(positions[:, None, :], per_atom_inverse).squeeze(1) * grid
    index = (torch.floor(relative) if order % 2 == 0 else torch.round(relative)).long()
    offsets = relative - (index+.5 if order % 2 == 0 else index)
    weights, gradients = interpolator._compute_1d_weights(offsets, int(d is not None))
    sx, sy, sz = shifts.unbind(0)
    wx, wy, wz = weights[sx,:,0], weights[sy,:,1], weights[sz,:,2]
    values = wx*wy*wz*q if q is not None else torch.zeros_like(wx)
    if d is not None:
        fractional = torch.bmm(d[:,None,:], per_atom_inverse).squeeze(1) * grid
        values = (values + fractional[:,0]*gradients[sx,:,0]*wy*wz
                  + fractional[:,1]*wx*gradients[sy,:,1]*wz
                  + fractional[:,2]*wx*wy*gradients[sz,:,2])
    shift = 1-(order+1)//2
    ix = (index[:,0]+sx[:,None]+shift) % shape[0]
    iy = (index[:,1]+sy[:,None]+shift) % shape[1]
    iz = (index[:,2]+sz[:,None]+shift) % shape[2]
    flat = atom_batch[None]*size+(ix*shape[1]+iy)*shape[2]+iz
    density = positions.new_zeros(cell.shape[0]*size).scatter_add(0, flat.reshape(-1), values.reshape(-1)).reshape((cell.shape[0],)+shape)
    spectrum = torch.fft.rfftn(density, dim=(-3,-2,-1))
    metric = torch.bmm(inverse.transpose(1,2), inverse) * (2*torch.pi)**2
    x, y, z = frequencies
    x, y, z = x[None,:,None,None], y[None,None,:,None], z[None,None,None,:]
    g = lambda i,j: metric[:,i,j,None,None,None]
    k2 = (g(0,0)*x.square()+g(1,1)*y.square()+g(2,2)*z.square()
          +(g(0,1)+g(1,0))*x*y+(g(0,2)+g(2,0))*x*z+(g(1,2)+g(2,1))*y*z)
    bx, by, bz, eps, power, maximum = influence
    response = bx[:,None,None]*by[None,:,None]*bz[None,None,:]
    correction = response.clamp_min(eps).pow(-power)
    if maximum is not None:
        correction = correction.clamp_max(maximum)
    safe = torch.where(k2 == 0, torch.ones_like(k2), k2)
    green = 4*torch.pi*torch.exp(-safe/(4*alpha**2))/safe*correction
    green = torch.where(k2 == 0, torch.zeros_like(green), green)
    energy = .5*((spectrum.real.square()+spectrum.imag.square())*green*multiplicity).sum((-3,-2,-1), dtype=torch.float64)/volume
    if self_interaction:
        if q is not None:
            energy = energy-alpha/math.sqrt(torch.pi)*torch.zeros_like(energy).index_add(0, atom_batch, q.square().double())
        if d is not None:
            energy = energy-2*alpha**3/(3*math.sqrt(torch.pi))*torch.zeros_like(energy).index_add(0, atom_batch, d.square().sum(-1).double())
    return energy*norm


def activate():
    import hotpp.training_long_range as module
    module.Mesh = MetricMesh
    module.pme_energy = pme_metric_energy


if __name__ == '__main__':
    import runpy
    import sys
    from pathlib import Path
    # Give Dynamo a stable importable module for this candidate's globals.
    # run_path temporarily replaces __main__ with the benchmark entry point.
    from pme_metric_candidate import activate as activate_named_module
    activate_named_module()
    target = Path(__file__).with_name(sys.argv.pop(1))
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name='__main__')
