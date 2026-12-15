"""Seventh-order PME assignment for Flash force/strain training.

One block visits one atom's periodic stencil. Derivatives are contractions
against the incoming grid field, without saving [343, atoms] edge arrays.
"""
import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


def spline_coefficients(device):
    # Rows of the centered order-seven spline in InterpolationMethod.
    # Powers increase across a row. Keep the same common denominator.
    return torch.tensor([
        [1, -12, 60, -160, 240, -192, 64],
        [722, -2832, 4440, -3200, 480, 768, -384],
        [10543, -17340, 4740, 6880, -4080, -960, 960],
        [23548, 0, -18480, 0, 6720, 0, -1280],
        [10543, 17340, 4740, -6880, -4080, 960, 960],
        [722, 2832, 4440, 3200, 480, -768, -384],
        [1, 12, 60, 160, 240, 192, 64],
    ], dtype=torch.float32, device=device) / 46080.


@triton.jit
def _basis(table, shift, x):
    # Simultaneous Horner evaluation of W through W''''. Unused higher
    # derivatives are eliminated for primal and first-order kernels.
    p = tl.load(table + 7 * shift + 6)
    d = tl.full(shift.shape, 0., tl.float32)
    dd = d
    d3 = d
    d4 = d
    for j in tl.static_range(6):
        d4 = d4 * x + 4. * d3
        d3 = d3 * x + 3. * dd
        dd = dd * x + 2. * d
        d = d * x + p
        p = p * x + tl.load(table + 7 * shift + 5 - j)
    return p, d, dd, d3, d4


@triton.jit
def _triplet(basis, order: tl.constexpr):
    return basis[order], basis[order+1], basis[order+2]


@triton.jit
def _axis(index, slot, size):
    # Triton remainder follows C for negative coordinates.
    i = (tl.load(index) % size).to(tl.int32)
    return (i + slot - 3 + 4 * size) % size


@triton.jit
def _stencil(M, INDEX, BATCH, COEFF, FIELD, TANGENT, OUT, DERIV,
             B, X, Y, Z, MODE: tl.constexpr, TERMS: tl.constexpr):
    atom = tl.program_id(0)
    lane = tl.arange(0, 512)
    b = tl.load(BATCH + atom).to(tl.int32)
    valid = (lane < 343) & (b >= 0) & (b < B)
    i, j, k = lane // 49 % 7, lane // 7 % 7, lane % 7
    ix = _axis(INDEX + 3*atom, i, X)
    iy = _axis(INDEX + 3*atom + 1, j, Y)
    iz = _axis(INDEX + 3*atom + 2, k, Z)
    idx = ((b*X + ix)*Y + iy)*Z + iz
    pos = atom * (3 + len(TERMS))
    x = _basis(COEFF, i, tl.load(M + pos))
    y = _basis(COEFF, j, tl.load(M + pos + 1))
    z = _basis(COEFF, k, tl.load(M + pos + 2))
    val = tl.full((512,), 0., tl.float32)
    gx, gy, gz = val, val, val
    if MODE != 0:
        field = tl.load(FIELD + idx, valid, 0.)
    if MODE == 2:
        u = tl.load(TANGENT + pos)
        v = tl.load(TANGENT + pos + 1)
        w = tl.load(TANGENT + pos + 2)
    for term in tl.static_range(len(TERMS)):
        bx = _triplet(x, TERMS[term][0])
        by = _triplet(y, TERMS[term][1])
        bz = _triplet(z, TERMS[term][2])
        off = pos + 3 + term
        m = tl.load(M + off)
        phi = bx[0] * by[0] * bz[0]
        if MODE == 0:
            val += m * phi
        else:
            dx = bx[1] * by[0] * bz[0]
            dy = bx[0] * by[1] * bz[0]
            dz = bx[0] * by[0] * bz[1]
            if MODE == 1:
                gx += m * dx
                gy += m * dy
                gz += m * dz
                tl.store(DERIV + off, tl.sum(field * phi, 0))
            else:
                # Directional derivative of both the grid and the pullback.
                dm = tl.load(TANGENT + off)
                dot = u*dx + v*dy + w*dz
                val += dm*phi + m*dot
                xy = bx[1] * by[1] * bz[0]
                xz = bx[1] * by[0] * bz[1]
                yz = bx[0] * by[1] * bz[1]
                gx += dm*dx + m*(u*bx[2]*by[0]*bz[0] + v*xy + w*xz)
                gy += dm*dy + m*(u*xy + v*bx[0]*by[2]*bz[0] + w*yz)
                gz += dm*dz + m*(u*xz + v*yz + w*bx[0]*by[0]*bz[2])
                tl.store(DERIV + off, tl.sum(field * dot, 0))
    if MODE != 0:
        tl.store(DERIV + pos, tl.sum(field * gx, 0))
        tl.store(DERIV + pos + 1, tl.sum(field * gy, 0))
        tl.store(DERIV + pos + 2, tl.sum(field * gz, 0))
    if MODE != 1:
        tl.atomic_add(OUT + idx, val, valid, sem="relaxed")

# Offsets are differentiated along with the fractional multipoles. In the
# Hessian contraction the two identical off-diagonal terms cancel the 1/2.
_TERMS = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
          (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1))


def _launch(mode, m, index, batch, coeff, shape, field=None, tangent=None):
    n, width = m.shape
    out = m.new_zeros(shape) if mode != 1 else None
    grad = torch.empty_like(m) if mode != 0 else None
    if n:
        with torch.cuda.device(m.device):
            _stencil[(n,)](m, index, batch, coeff, field, tangent, out, grad, *shape,
                           mode, _TERMS[:width-3], num_warps=4)
    return out, grad


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, m, index, batch, coeff, field):
        ctx.save_for_backward(m, index, batch, coeff, field)
        return _launch(1, m, index, batch, coeff, field.shape, field)[1]

    @staticmethod
    @once_differentiable
    def backward(ctx, tangent):
        m, index, batch, coeff, field = ctx.saved_tensors
        df, dm = _launch(2, m, index, batch, coeff, field.shape, field, tangent.contiguous())
        return dm, None, None, None, df


class _Spread(torch.autograd.Function):
    @staticmethod
    def forward(ctx, m, index, batch, coeff, shape):
        ctx.save_for_backward(m, index, batch, coeff)
        return _launch(0, m, index, batch, coeff, shape)[0]

    @staticmethod
    def backward(ctx, field):
        return _Gather.apply(*ctx.saved_tensors, field.contiguous()), None, None, None, None


def spread(offsets, index, batch, coeff, shape, q, dipole, quad):
    """Deposit live fractional moments. Keep coordinate transforms in autograd."""
    parts = [offsets, q[:, None] if q is not None else offsets.new_zeros((len(offsets), 1))]
    if dipole is not None or quad is not None:
        parts.append(dipole if dipole is not None else torch.zeros_like(offsets))
    if quad is not None:
        parts.extend((.5 * quad.diagonal(dim1=-2, dim2=-1),
                      quad[:, 0, 1:3], quad[:, 1, 2:3]))
    m = torch.cat(parts, dim=1).contiguous()
    n = len(m)
    if (not m.is_cuda or m.dtype != torch.float32 or m.shape[1] not in (4, 7, 13)
            or index.shape != (n, 3) or batch.shape != (n,) or coeff.shape != (7, 7)
            or index.dtype != torch.long or batch.dtype != torch.long or coeff.dtype != m.dtype
            or any(t.device != m.device for t in (index, batch, coeff))
            or len(shape) != 4 or min(shape) < 1 or max(shape) >= 2**28
            or max(m.numel(), math.prod(shape)) >= 2**31):
        raise ValueError("Invalid or oversized Flash PME stencil")
    return _Spread.apply(m, index.contiguous(), batch.contiguous(), coeff.contiguous(), shape)
