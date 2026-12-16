"""Optional, independently checked storage for frozen native cubic splines."""
import torch


def _centered(coeff):
    # Translate the polynomial to u = t - 1/2. This limits error amplification
    # in both the value and the derivative when quantizing the last two terms.
    x, y, z, w = coeff.double().unbind(1)
    a = x + .5*(y + .5*(z + .5*w))
    b = y + z + .75*w
    c = z + 1.5*w
    # Each channel/interval gets its own power of two. Store the exponent
    # in the low three bits of the constant term, rounded to the nearest
    # representable magnitude with those bits. Validate the decoded result.
    bound = torch.maximum(c.abs()/524287, w.abs()/2047)
    exponent = torch.ceil(torch.log2(bound)).clamp(-36, -29).int()
    tag = exponent + 36
    absolute = a.abs().float().view(torch.int32)
    bits = ((absolute - tag + 4).clamp_min(0) & -8) | tag
    value = torch.copysign(bits.view(torch.float32), a.float())
    unit = torch.ldexp(torch.ones_like(w), exponent)
    p = (c/unit).round().clamp(-524288, 524287).int()
    q = (w/unit).round().clamp(-2048, 2047).int()
    # Center the derivative error 3*delta*u^2 on [-1/2, 1/2].
    slope = (b + .375*(w - q*unit)).float()
    return value, slope, (p << 12) | (q & 4095)


def _decode(value, slope, pair):
    exponent = (value.view(torch.int32) & 7) - 36
    unit = torch.ldexp(torch.ones_like(value), exponent)
    return value, slope, (pair >> 12)*unit, ((pair << 20) >> 20)*unit


def _pack(terms, width):
    # The two vector loads and one scalar load mirror read_coefficients.
    # Lay out each element slab separately. Native edges must have d>0,
    # so the final isolated-zero entry only preserves the slab stride.
    a, b, pair = terms
    n, channels = a.shape
    types = channels//(3*width)

    def split(t):
        return t.view(n, 3, types, width).permute(2, 0, 1, 3)

    v = torch.stack((split(a), split(b)), -1).view(torch.int32)
    q = split(pair)
    out = torch.zeros((types, n+1, width*9), dtype=torch.int32)
    out[:, :n, :4*width] = torch.cat((v[:, :, 0], v[:, :, 1]), -1).flatten(2)
    out[:, :n, 4*width:8*width] = torch.cat(
        (v[:, :, 2], q[:, :, :2].transpose(2, 3)), -1).flatten(2)
    out[:, :n, 8*width:] = q[:, :, 2]
    return out.flatten(0, 1)


class CheckedCubics:
    """Use the smaller layout only if every layer passes the original FP64 gates."""

    def __init__(self, width):
        self.width = width
        self.tables = []

    def __call__(self, table, scale, evaluate):
        if self.tables is None:
            return
        terms = _centered(table[:-1].flatten(2))
        a, b, c, d = _decode(*terms)
        left = torch.arange(len(a), dtype=torch.float64)
        for j in range(9):
            t = j/8.
            ref, slope = evaluate((left+t)/scale)
            u = t-.5
            v = a + u*(b + u*(c + u*d))
            g = (b + u*(2*c + 3*u*d))*scale
            if (not ((v.double()-ref).abs() <= 2e-7 + 1e-6*ref.abs()).all()
                    or not ((g.double()-slope).abs() <= 2e-7 + 1e-6*slope.abs()).all()):
                self.tables = None
                return
        self.tables.append(_pack(terms, self.width))
