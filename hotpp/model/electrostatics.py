"""Shared electrostatic conventions; geometry and charge remain differentiable."""
import torch

def coulomb_green(k2: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    safe = torch.where(k2 == 0, torch.ones_like(k2), k2)
    value = 4 * torch.pi * torch.exp(-safe / (4 * alpha**2)) / safe
    return torch.where(k2 == 0, torch.zeros_like(value), value)


def charge_self_energy(q2: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    return -alpha / torch.pi**0.5 * q2


def dipole_self_energy(d2: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    return -2 * alpha**3 / (3 * torch.pi**0.5) * d2


def cell_geometry(cell: torch.Tensor):
    a, b, c = cell.unbind(-2)
    bc = torch.linalg.cross(b, c)
    determinant = (a * bc).sum(-1)
    inverse = torch.stack((bc, torch.linalg.cross(c, a), torch.linalg.cross(a, b)), -1)
    return inverse / determinant[..., None, None], determinant.abs()
