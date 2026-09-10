"""Optional Cartesian invariant energy readouts for MiaoNet."""
import math
from typing import Dict

import torch
from torch import nn

from .equivalent import TensorLinear
from ..utils import EnvPara


class _InvariantEnergyReadout(nn.Module):
    def forward(self, input_tensors: Dict[int, torch.Tensor],
                batch_data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        hidden = self.activation(self.input_layer(self.features(input_tensors)))
        return {"site_energy": self.output_layer(hidden).squeeze(1)}


class DPA4CInvariantReadout(_InvariantEnergyReadout):
    """Compact l<=2 Cartesian invariant head inspired by DPA4C.

    HotPP's full rank-two block is split into its trace and symmetric traceless
    (STF) part. The latter uses an orthonormal five-component representation.
    Angular channel compression precedes exact Grams; low-rank probes supply
    all independent 112/222 contractions and the shared-intermediate quartic.
    Consecutive bias-free compression/alignment maps are represented by one
    learned map. This is a HotPP adapter, not a DPA4C checkpoint-compatible head.
    """
    __constants__ = ["vector_channels", "tensor_channels", "vector_rank", "feature_dim"]

    def __init__(self, n_dim: int, activate_fn: str = "silu"):
        super().__init__()
        if n_dim < 1:
            raise ValueError("Readout channel width must be positive")
        if EnvPara.ELEMENT_MODE != "none":
            raise ValueError("DPA4C readout currently requires eleMode=none")
        # Matches DPA4C's width profile for C=8,16,32,64,128; cap for tiny tests.
        self.vector_channels = min(n_dim, max(4, 1 << (n_dim.bit_length() // 2)))
        self.tensor_channels = min(n_dim, max(4, self.vector_channels // 2))
        self.vector_rank = self.tensor_channels
        self.vector_projection = TensorLinear(n_dim, self.vector_channels, bias=False)
        self.tensor_projection = TensorLinear(n_dim, self.tensor_channels, bias=False)
        self.vector_probe = (nn.Identity() if self.vector_rank == self.vector_channels
                             else TensorLinear(self.vector_channels, self.vector_rank, bias=False))
        # Two STF probes suffice for the compact DPA4C profile (one for C=1).
        tensor_rank = min(2, self.tensor_channels)
        self.tensor_probe = TensorLinear(self.tensor_channels, tensor_rank, bias=False)
        for probe in (self.vector_probe, self.tensor_probe):
            if isinstance(probe, TensorLinear):
                nn.init.orthogonal_(probe.linear.weight)
        for name, width in (("v", self.vector_channels), ("q", self.tensor_channels),
                            ("probe", self.vector_rank)):
            indices = torch.triu_indices(width, width)
            self.register_buffer(name + "_row", indices[0])
            self.register_buffer(name + "_col", indices[1])
            self.register_buffer(name + "_scale", torch.where(
                indices[0] == indices[1], 1.0, math.sqrt(2.0)))
        # Independent symmetric probe triples, with permutation multiplicities.
        triples = [(a, b, c) for a in range(tensor_rank)
                   for b in range(a, tensor_rank) for c in range(b, tensor_rank)]
        self.register_buffer("triple_a", torch.tensor([t[0] for t in triples]))
        self.register_buffer("triple_b", torch.tensor([t[1] for t in triples]))
        self.register_buffer("triple_c", torch.tensor([t[2] for t in triples]))
        self.register_buffer("triple_scale", torch.tensor([
            1.0 if a == c else math.sqrt(3.0) for a, b, c in triples]))
        self.feature_dim = (2 * n_dim + self.vector_channels * (self.vector_channels + 1) // 2
                            + self.tensor_channels * (self.tensor_channels + 1) // 2
                            + self.vector_rank * (self.vector_rank + 1) // 2 * tensor_rank
                            + len(triples) + self.vector_rank * tensor_rank)
        self.input_layer = nn.Linear(self.feature_dim, n_dim)
        self.activation = {"silu": nn.SiLU, "jilu": nn.SiLU, "tanh": nn.Tanh,
                           "relu": nn.ReLU, "none": nn.Identity}[activate_fn]()
        self.output_layer = nn.Linear(n_dim, 1)

    def features(self, tensors: Dict[int, torch.Tensor]) -> torch.Tensor:
        q = tensors[2]
        trace = q.diagonal(dim1=-2, dim2=-1).sum(-1)
        # Orthonormal STF coordinates; symmetrization also handles arbitrary Q.
        packed = torch.stack(((q[:, :, 0, 0] - q[:, :, 1, 1]) / math.sqrt(2.0),
                              (q[:, :, 0, 0] + q[:, :, 1, 1] - 2*q[:, :, 2, 2]) / math.sqrt(6.0),
                              (q[:, :, 0, 1] + q[:, :, 1, 0]) / math.sqrt(2.0),
                              (q[:, :, 0, 2] + q[:, :, 2, 0]) / math.sqrt(2.0),
                              (q[:, :, 1, 2] + q[:, :, 2, 1]) / math.sqrt(2.0)), dim=-1)
        v = self.vector_projection(tensors[1])
        q5 = self.tensor_projection(packed)
        # Compute only independent Gram entries; avoid materializing C x C.
        vg = (v[:, self.v_row] * v[:, self.v_col]).sum(-1) * self.v_scale
        qg = (q5[:, self.q_row] * q5[:, self.q_col]).sum(-1) * self.q_scale
        vp = self.vector_probe(v)
        qp = self.tensor_probe(q5)
        a = qp[:, :, 0] / math.sqrt(2.0) + qp[:, :, 1] / math.sqrt(6.0)
        d = -qp[:, :, 0] / math.sqrt(2.0) + qp[:, :, 1] / math.sqrt(6.0)
        f = -2 * qp[:, :, 1] / math.sqrt(6.0)
        b, c, e = qp[:, :, 2] / math.sqrt(2.0), qp[:, :, 3] / math.sqrt(2.0), qp[:, :, 4] / math.sqrt(2.0)
        # Qv for every tensor/vector probe pair, reused in 112 and quartic.
        x, y, z = vp[:, None, :, 0], vp[:, None, :, 1], vp[:, None, :, 2]
        qvx = a.unsqueeze(-1)*x + b.unsqueeze(-1)*y + c.unsqueeze(-1)*z
        qvy = b.unsqueeze(-1)*x + d.unsqueeze(-1)*y + e.unsqueeze(-1)*z
        qvz = c.unsqueeze(-1)*x + e.unsqueeze(-1)*y + f.unsqueeze(-1)*z
        cubic112 = (x[:, :, self.probe_row]*qvx[:, :, self.probe_col]
                    + y[:, :, self.probe_row]*qvy[:, :, self.probe_col]
                    + z[:, :, self.probe_row]*qvz[:, :, self.probe_col])
        cubic112 = cubic112 * self.probe_scale * (-1.0 / math.sqrt(5.0))
        quartic = qvx.square() + qvy.square() + qvz.square()
        # With <=2 tensor probes every independent triple has a repeated index.
        # tr(A^2 B), using six symmetric entries, avoids batched 3x3 GEMMs.
        repeated = self.triple_b
        other = self.triple_a + self.triple_c - self.triple_b
        aa, bb, cc = a[:, repeated], b[:, repeated], c[:, repeated]
        dd, ee, ff = d[:, repeated], e[:, repeated], f[:, repeated]
        cubic222 = ((aa*aa + bb*bb + cc*cc)*a[:, other]
                    + (bb*bb + dd*dd + ee*ee)*d[:, other]
                    + (cc*cc + ee*ee + ff*ff)*f[:, other]
                    + 2*((aa*bb + bb*dd + cc*ee)*b[:, other]
                         + (aa*cc + bb*ee + cc*ff)*c[:, other]
                         + (bb*cc + dd*ee + ee*ff)*e[:, other]))
        cubic222 = cubic222 * self.triple_scale
        return torch.cat([tensors[0], trace / math.sqrt(3.0), vg, qg,
                          cubic112.flatten(1), cubic222, quartic.flatten(1)], dim=1)




class TensorInvariantReadout(_InvariantEnergyReadout):
    """Local O(3)-invariant energy head using Cartesian ranks zero, one and two.

    Independent bias-free channel maps yield low-rank cross-channel quadratic
    forms. The cubic mode additionally couples ranks (1, 2, 1) and (2, 2, 2).
    Q is a full Cartesian tensor, not an assumed traceless irreducible tensor:
    its trace is retained. All spatial indices are contracted after neighbor
    aggregation, so this head adds no edge traversal or message-passing layer.
    """
    __constants__ = ["cubic"]

    def __init__(self, n_dim: int, mode: str = "cubic", activate_fn: str = "silu"):
        super().__init__()
        if mode not in ("quadratic", "cubic"):
            raise ValueError("Tensor readout mode must be quadratic or cubic")
        if EnvPara.ELEMENT_MODE != "none":
            raise ValueError("Tensor invariant readout currently requires eleMode=none")
        self.cubic = mode == "cubic"
        self.vector_left = TensorLinear(n_dim, n_dim, bias=False)
        self.vector_right = TensorLinear(n_dim, n_dim, bias=False)
        self.tensor_left = TensorLinear(n_dim, n_dim, bias=False)
        self.tensor_right = TensorLinear(n_dim, n_dim, bias=False)
        self.input_layer = nn.Linear(n_dim * (6 if self.cubic else 4), n_dim)
        self.activation = {"silu": nn.SiLU, "jilu": nn.SiLU, "tanh": nn.Tanh,
                           "relu": nn.ReLU, "none": nn.Identity}[activate_fn]()
        self.output_layer = nn.Linear(n_dim, 1)

    def features(self, tensors: Dict[int, torch.Tensor]) -> torch.Tensor:
        v = self.vector_left(tensors[1])
        w = self.vector_right(tensors[1])
        q = self.tensor_left(tensors[2])
        r = self.tensor_right(tensors[2])
        features = [tensors[0], q.diagonal(dim1=-2, dim2=-1).mean(-1),
                    (v * w).mean(-1), (q * r).flatten(2).mean(-1)]
        if self.cubic:
            qw = (q * w.unsqueeze(-2)).sum(-1)
            features.append((v * qw).sum(-1) / 9.0)
            qq = torch.matmul(q, q)
            features.append((qq * q.transpose(-1, -2)).sum((-1, -2)) / 27.0)
        return torch.cat(features, dim=1)
