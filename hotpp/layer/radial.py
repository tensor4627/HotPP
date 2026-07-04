import torch
import numpy as np
from .base import RadialLayer, CutoffLayer
from torch import nn
from typing import Dict, List, Optional, Sequence, Union


__all__ = [
    "ChebyshevPoly",
    "SpinChebyshevPoly",
    "LinearSpinChebyshevPoly",
    "ElementSpinChebyshevPoly",
    "ElementLinearSpinChebyshevPoly",
    "BesselPoly",
    "MLPPoly",
    "BehlerG2",
]


class ChebyshevPoly(RadialLayer):
    """
    Atomic cluster expansion for accurate and transferable interatomic potentials    Eq. (24)
    """

    def __init__(
        self,
        r_max: float,
        r_min: float = 0.5,
        n_max: int = 8,
        lamb: float = 5.0,
        cutoff_fn: Optional[CutoffLayer] = None,
    ) -> None:
        super().__init__(n_channel=n_max, cutoff_fn=cutoff_fn)
        self.r_min = r_min
        self.r_max = r_max
        self.n_max = n_max
        self.lamb = lamb
        self.norm = torch.tensor(np.exp(lamb) - 1, dtype=torch.float32)
        n = torch.arange(1, self.n_max + 1)
        self.register_buffer("n", n)

    def radial(
        self,
        d: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.clamp(
            (d - self.r_min) / (self.r_max - self.r_min),
            min=1e-6,
            max=1.0 - 1e-6,
        )
        out = torch.cos(torch.arccos(2 * x - 1) * self.n)
        # x = 2 * (1 - x) ** 2 - 1
        # out = 0.5 * torch.cos(torch.arccos(x) * self.n) + 1
        # x = 1 - 2 * (torch.exp(self.lamb * (1 - x)) - 1) / self.norm
        # out = (1 - torch.cos(torch.arccos(x) * self.n)) * 0.5
        return out

    def replicate(self):
        return self.__class__(
            self.r_max, self.r_min, self.n_max, self.lamb, self.cutoff_fn
        )


# DIRECTIONAL MESSAGE PASSING FOR MOLECULAR GRAPHS
class BesselPoly(RadialLayer):
    def __init__(
        self,
        r_max: float,
        n_max: int = 8,
        cutoff_fn: Optional[CutoffLayer] = None,
    ) -> None:
        super().__init__(n_channel=n_max, cutoff_fn=cutoff_fn)
        self.n_max = n_max
        self.r_max = r_max
        freqs = torch.arange(1, n_max + 1, dtype=torch.float32) * np.pi / r_max
        freqs.requires_grad_()
        self.freqs = nn.Parameter(freqs)

    def radial(self, d: torch.Tensor) -> torch.Tensor:
        norm = torch.where(d == 0.0, 1.0, d) * (self.freqs)
        out = torch.sin(d * self.freqs) / norm
        return out

    def replicate(self):
        return self.__class__(self.r_max, self.n_max, self.cutoff_fn)


class MLPPoly(RadialLayer):
    def __init__(
        self,
        n_hidden: List,
        radial_fn: RadialLayer,
        activate_fn: nn.Module = nn.SiLU(),
        cutoff_fn: Optional[CutoffLayer] = None,
    ) -> None:
        super().__init__(n_channel=n_hidden[-1], cutoff_fn=cutoff_fn)
        self.n_hidden = n_hidden
        self.radial_fn = radial_fn
        self.activate_fn = activate_fn
        x = [nn.Linear(radial_fn.n_channel, n_hidden[0], bias=False)]
        for n_in, n_out in zip(n_hidden[:-1], n_hidden[1:]):
            x.extend([activate_fn, nn.Linear(n_in, n_out)])
        self.mlp = nn.Sequential(*x)

    def radial(self, d: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.radial_fn(d.squeeze(1)))

    def replicate(self):
        return self.__class__(
            self.n_hidden, self.radial_fn.replicate(), self.activate_fn, self.cutoff_fn
        )


# class KANPoly(RadialLayer):
#     def __init__(self,
#                  n_hidden     : List[int],
#                  radial_fn    : RadialLayer,
#                  cutoff_fn    : Optional[CutoffLayer]=None,
#                  ) -> None:
#         super().__init__(n_channel=n_hidden[-1] * radial_fn.n_channel, cutoff_fn=cutoff_fn)
#         self.n_hidden = n_hidden
#         self.radial_fn = radial_fn
#         self.kan = nn.ModuleList([nn.Linear(radial_fn.n_channel, n_hidden[0])])
#         for n_in, n_out in zip(n_hidden[:-1], n_hidden[1:]):
#             self.kan.append(nn.Linear(radial_fn.n_channel * n_in, n_out))

#     def forward(self,
#                 distances: torch.Tensor,
#                 ) -> torch.Tensor:
#         out = distances
#         for kan_layer in self.kan:
#             out = kan_layer(self.radial_fn(out))
#         return out

#     def replicate(self):
#         return self.__class__(self.n_hidden, self.radial_fn.replicate(), self.activate_fn, self.cutoff_fn)


class SpinChebyshevPoly(RadialLayer):
    def __init__(
        self,
        spin_max: float,
        spin_min: float = 0.001,
        n_max: int = 8,
    ) -> None:
        super().__init__(n_channel=n_max - 1)
        self.spin_max = spin_max
        self.spin_min = spin_min
        self.n_max = n_max
        n = torch.arange(1, self.n_max)
        self.register_buffer("n", n)

    def radial(
        self,
        d: torch.Tensor,
    ) -> torch.Tensor:
        # set minimum to avoid NaN, for torch.cos(torch.arccos(x) * self.n) unstable at x=1
        x = 1 - 2 * (d.clamp(min=self.spin_min, max=self.spin_max) / self.spin_max) ** 2
        out = (1 - torch.cos(torch.arccos(x) * self.n)) * 0.5
        # out = torch.cos(torch.arccos(x) * self.n)
        return out

    def replicate(self):
        return self.__class__(
            spin_max=self.spin_max, spin_min=self.spin_min, n_max=self.n_max
        )


class LinearSpinChebyshevPoly(RadialLayer):
    def __init__(
        self,
        spin_max: float,
        spin_min: float = 0.0,
        n_max: int = 8,
    ) -> None:
        super().__init__(n_channel=n_max - 1)
        self.spin_max = spin_max
        self.spin_min = spin_min
        self.n_max = n_max

    @staticmethod
    def _chebyshev_basis(x: torch.Tensor, n_max: int) -> torch.Tensor:
        basis = []
        t_prev = torch.ones_like(x)
        t_curr = x
        for n in range(1, n_max):
            if n == 1:
                t_n = t_curr
            else:
                t_n = 2 * x * t_curr - t_prev
                t_prev, t_curr = t_curr, t_n
            basis.append((1 - t_n) * 0.5)
        return torch.cat(basis, dim=-1)

    def radial(
        self,
        d: torch.Tensor,
    ) -> torch.Tensor:
        r = d.clamp(min=self.spin_min, max=self.spin_max) / self.spin_max
        x = 1 - 2 * r
        return self._chebyshev_basis(x, self.n_max)

    def replicate(self):
        return self.__class__(
            spin_max=self.spin_max, spin_min=self.spin_min, n_max=self.n_max
        )


class ElementSpinChebyshevPoly(RadialLayer):
    def __init__(
        self,
        spin_max: Union[Dict[Union[int, str], float], Sequence[float]],
        elements: Optional[Sequence[int]] = None,
        spin_min: Union[float, Dict[Union[int, str], float], Sequence[float]] = 0.001,
        n_max: int = 8,
    ) -> None:
        super().__init__(n_channel=n_max - 1)
        self.n_max = n_max
        self.elements = self._resolve_elements(spin_max, elements)
        max_by_element = self._resolve_element_values(spin_max, self.elements)
        min_by_element = self._resolve_element_values(spin_min, self.elements)

        max_atomic_number = max(self.elements)
        spin_max_by_z = torch.ones(max_atomic_number + 1, dtype=torch.float32)
        spin_min_by_z = torch.ones(max_atomic_number + 1, dtype=torch.float32) * 0.001
        for z in self.elements:
            spin_max_by_z[z] = max_by_element[z]
            spin_min_by_z[z] = min_by_element[z]
        self.register_buffer("spin_max_by_z", spin_max_by_z)
        self.register_buffer("spin_min_by_z", spin_min_by_z)

        n = torch.arange(1, self.n_max)
        self.register_buffer("n", n)

    @staticmethod
    def _resolve_elements(
        values: Union[Dict[Union[int, str], float], Sequence[float]],
        elements: Optional[Sequence[int]],
    ) -> List[int]:
        if elements is not None:
            return [int(z) for z in elements]
        if isinstance(values, dict):
            return sorted(int(z) for z in values.keys())
        raise ValueError("elements must be provided when spin_max is a sequence")

    @staticmethod
    def _resolve_element_values(
        values: Union[float, Dict[Union[int, str], float], Sequence[float]],
        elements: Sequence[int],
    ) -> Dict[int, float]:
        if isinstance(values, dict):
            out = {int(z): float(v) for z, v in values.items()}
            missing = [z for z in elements if z not in out]
            if missing:
                raise ValueError(f"Missing spin radial values for elements: {missing}")
            return {z: out[z] for z in elements}
        if isinstance(values, (list, tuple)):
            if len(values) != len(elements):
                raise ValueError(
                    "Element-ordered spin radial values must match elements length"
                )
            return {z: float(v) for z, v in zip(elements, values)}
        return {z: float(values) for z in elements}

    def forward(
        self,
        distances: torch.Tensor,
        batch_data: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if batch_data is None or "atomic_number" not in batch_data:
            raise ValueError(
                "ElementSpinChebyshevPoly requires batch_data['atomic_number']"
            )
        atomic_number = batch_data["atomic_number"].long()
        d = distances.unsqueeze(-1)
        spin_max = self.spin_max_by_z[atomic_number].unsqueeze(-1)
        spin_min = self.spin_min_by_z[atomic_number].unsqueeze(-1)
        x = 1 - 2 * (d.clamp(min=spin_min, max=spin_max) / spin_max) ** 2
        return (1 - torch.cos(torch.arccos(x) * self.n)) * 0.5

    def replicate(self):
        spin_max = {z: float(self.spin_max_by_z[z].detach().cpu()) for z in self.elements}
        spin_min = {z: float(self.spin_min_by_z[z].detach().cpu()) for z in self.elements}
        return self.__class__(
            spin_max=spin_max,
            elements=self.elements,
            spin_min=spin_min,
            n_max=self.n_max,
        )


class ElementLinearSpinChebyshevPoly(ElementSpinChebyshevPoly):
    def forward(
        self,
        distances: torch.Tensor,
        batch_data: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if batch_data is None or "atomic_number" not in batch_data:
            raise ValueError(
                "ElementLinearSpinChebyshevPoly requires batch_data['atomic_number']"
            )
        atomic_number = batch_data["atomic_number"].long()
        d = distances.unsqueeze(-1)
        spin_max = self.spin_max_by_z[atomic_number].unsqueeze(-1)
        spin_min = self.spin_min_by_z[atomic_number].unsqueeze(-1)
        r = d.clamp(min=spin_min, max=spin_max) / spin_max
        x = 1 - 2 * r
        return LinearSpinChebyshevPoly._chebyshev_basis(x, self.n_max)


class BehlerG2(RadialLayer):
    def __init__(
        self,
        r_max: Optional[float] = None,
        n_max: Optional[int] = None,
        offset: Optional[torch.Tensor] = None,
        coeff: Optional[torch.Tensor] = None,
        cutoff_fn: Optional[CutoffLayer] = None,
    ) -> None:
        if n_max is None:
            n_max = len(offset)
        super().__init__(n_channel=n_max, cutoff_fn=cutoff_fn)
        if offset is None:
            offset = torch.linspace(0.0, r_max, n_max)
            coeff = torch.ones_like(offset) * -0.5 / (offset[1] - offset[0]).item() ** 2
        offset.requires_grad_()
        coeff.requires_grad_()
        self.offset = nn.Parameter(offset)
        self.coeff = nn.Parameter(coeff)

    def radial(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.coeff * (d - self.offset.view(1, -1)) ** 2)

    def replicate(self):
        return self.__class__(
            offset=self.offset.clone(),
            coeff=self.coeff.clone(),
            cutoff_fn=self.cutoff_fn,
        )
