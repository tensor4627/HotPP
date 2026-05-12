import math
from typing import Optional, Sequence, Tuple

import torch
import torch.fft


def _next_smooth_size(n: int, primes: Tuple[int, ...] = (2, 3, 5)) -> int:
    """Return the smallest prime-smooth integer >= n."""
    n = max(1, int(n))
    while True:
        m = n
        for p in primes:
            while m % p == 0 and m > 1:
                m //= p
        if m == 1:
            return n
        n += 1


def compute_mesh_size(
    cell: torch.Tensor,
    grid_space: float,
    explicit_grid_size: Optional[Sequence[int]] = None,
    strategy: str = "smooth",
    smooth_primes: Tuple[int, ...] = (2, 3, 5),
) -> torch.Tensor:
    """
    Compute mesh size [nx, ny, nz].

    Strategies:
    - "power2": next power-of-two for each axis.
    - "smooth": next smooth number (2/3/5 factors by default), FFT-friendly and finer than power-of-two.
    - "ceil": direct ceil target, fully monotonic with grid_space.
    """
    # MOD-1（网格策略）：支持显式网格与可选策略
    # {"power2", "smooth", "ceil"}，不再局限于固定 2 的幂次网格。
    if explicit_grid_size is not None:
        if len(explicit_grid_size) != 3:
            raise ValueError("explicit_grid_size must have 3 integers, e.g. [nx, ny, nz].")
        out = torch.tensor(explicit_grid_size, dtype=torch.long, device=cell.device)
        if torch.any(out <= 0):
            raise ValueError("explicit_grid_size entries must be positive.")
        return out

    if grid_space <= 0:
        raise ValueError("grid_space must be positive when explicit_grid_size is not provided.")

    basis_norms = torch.linalg.norm(cell, dim=1)
    # Keep the same target convention as old code:
    # N_target ~= ceil(2*|a|/h + 1)
    target = torch.ceil(2.0 * basis_norms / grid_space + 1.0).to(torch.long)
    target = torch.clamp(target, min=8)

    out = []
    for n in target.tolist():
        if strategy == "power2":
            n = 1 << (int(n - 1).bit_length())
        elif strategy == "smooth":
            n = _next_smooth_size(int(n), primes=smooth_primes)
        elif strategy == "ceil":
            n = int(n)
        else:
            raise ValueError("strategy must be one of {'power2', 'smooth', 'ceil'}.")
        out.append(n)
    return torch.tensor(out, dtype=torch.long, device=cell.device)


class P3MInterpolator:
    """P3M interpolation (scalar assignment only)."""

    def __init__(self, interpolation_order: int):
        if interpolation_order < 1 or interpolation_order > 7:
            raise ValueError("Only interpolation_order from 1 to 7 are supported.")
        self.interpolation_order = interpolation_order
        self.grid_size = None
        self.device = None

    def bind_grid(self, grid_size: torch.Tensor):
        self.grid_size = grid_size
        self.device = grid_size.device

    def _compute_1d_weights(self, x: torch.Tensor) -> torch.Tensor:
        if self.interpolation_order == 1:
            w = torch.ones((1, x.shape[0], x.shape[1]), dtype=x.dtype, device=self.device)
        elif self.interpolation_order == 2:
            w = torch.stack([0.5 * (1 - 2 * x), 0.5 * (1 + 2 * x)])
        elif self.interpolation_order == 3:
            x2 = x.pow(2)
            w = torch.stack(
                [
                    1 / 8 * (1 - 4 * x + 4 * x2),
                    1 / 4 * (3 - 4 * x2),
                    1 / 8 * (1 + 4 * x + 4 * x2),
                ]
            )
        elif self.interpolation_order == 4:
            x2 = x.pow(2)
            x3 = x.pow(3)
            w = torch.stack(
                [
                    1 / 48 * (1 - 6 * x + 12 * x2 - 8 * x3),
                    1 / 48 * (23 - 30 * x - 12 * x2 + 24 * x3),
                    1 / 48 * (23 + 30 * x - 12 * x2 - 24 * x3),
                    1 / 48 * (1 + 6 * x + 12 * x2 + 8 * x3),
                ]
            )
        elif self.interpolation_order == 5:
            x2 = x.pow(2)
            x3 = x.pow(3)
            x4 = x.pow(4)
            w = torch.stack(
                [
                    1 / 384 * (1 - 8 * x + 24 * x2 - 32 * x3 + 16 * x4),
                    1 / 96 * (19 - 44 * x + 24 * x2 + 16 * x3 - 16 * x4),
                    1 / 192 * (115 - 120 * x2 + 48 * x4),
                    1 / 96 * (19 + 44 * x + 24 * x2 - 16 * x3 - 16 * x4),
                    1 / 384 * (1 + 8 * x + 24 * x2 + 32 * x3 + 16 * x4),
                ]
            )
        elif self.interpolation_order == 6:
            x2 = x.pow(2)
            x3 = x.pow(3)
            x4 = x.pow(4)
            x5 = x.pow(5)
            w = torch.stack(
                [
                    1 / 3840 * (1 - 10 * x + 40 * x2 - 80 * x3 + 80 * x4 - 32 * x5),
                    1 / 3840 * (237 - 750 * x + 840 * x2 - 240 * x3 - 240 * x4 + 160 * x5),
                    1 / 1920 * (841 - 770 * x - 440 * x2 + 560 * x3 + 80 * x4 - 160 * x5),
                    1 / 1920 * (841 + 770 * x - 440 * x2 - 560 * x3 + 80 * x4 + 160 * x5),
                    1 / 3840 * (237 + 750 * x + 840 * x2 + 240 * x3 - 240 * x4 - 160 * x5),
                    1 / 3840 * (1 + 10 * x + 40 * x2 + 80 * x3 + 80 * x4 + 32 * x5),
                ]
            )
        elif self.interpolation_order == 7:
            x2 = x.pow(2)
            x3 = x.pow(3)
            x4 = x.pow(4)
            x5 = x.pow(5)
            x6 = x.pow(6)
            w = torch.stack(
                [
                    1 / 46080 * (1 - 12 * x + 60 * x2 - 160 * x3 + 240 * x4 - 192 * x5 + 64 * x6),
                    1 / 23040 * (361 - 1416 * x + 2220 * x2 - 1600 * x3 + 240 * x4 + 384 * x5 - 192 * x6),
                    1 / 46080 * (10543 - 17340 * x + 4740 * x2 + 6880 * x3 - 4080 * x4 - 960 * x5 + 960 * x6),
                    1 / 11520 * (5887 - 4620 * x2 + 1680 * x4 - 320 * x6),
                    1 / 46080 * (10543 + 17340 * x + 4740 * x2 - 6880 * x3 - 4080 * x4 + 960 * x5 + 960 * x6),
                    1 / 23040 * (361 + 1416 * x + 2220 * x2 + 1600 * x3 + 240 * x4 - 384 * x5 - 192 * x6),
                    1 / 46080 * (1 + 12 * x + 60 * x2 + 160 * x3 + 240 * x4 + 192 * x5 + 64 * x6),
                ]
            )
        else:
            raise ValueError("Only interpolation_order from 1 to 7 are supported.")
        return w

    def prepare(self, positions: torch.Tensor, icell: torch.Tensor):
        positions_rel = self.grid_size.to(dtype=positions.dtype) * torch.matmul(positions, icell)
        even = self.interpolation_order % 2 == 0
        if even:
            positions_rel_idx = torch.floor(positions_rel).long()
            offsets = positions_rel - (positions_rel_idx + 0.5)
        else:
            positions_rel_idx = torch.round(positions_rel).long()
            offsets = positions_rel - positions_rel_idx

        self.interpolation_weights = self._compute_1d_weights(offsets)

        indices_to_interpolate = torch.stack(
            [
                (positions_rel_idx + i) % self.grid_size
                for i in range(
                    1 - (self.interpolation_order + 1) // 2,
                    1 + self.interpolation_order // 2,
                )
            ],
            dim=0,
        )

        x_shifts, y_shifts, z_shifts = torch.meshgrid(
            torch.arange(self.interpolation_order, device=self.device),
            torch.arange(self.interpolation_order, device=self.device),
            torch.arange(self.interpolation_order, device=self.device),
            indexing="ij",
        )
        self.shifts = torch.stack([x_shifts.flatten(), y_shifts.flatten(), z_shifts.flatten()])
        self.x_indices = indices_to_interpolate[self.shifts[0], :, 0]
        self.y_indices = indices_to_interpolate[self.shifts[1], :, 1]
        self.z_indices = indices_to_interpolate[self.shifts[2], :, 2]

    def assign_scalar(self, particle_values: torch.Tensor) -> torch.Tensor:
        nx, ny, nz = [int(v) for v in self.grid_size.tolist()]
        rho_mesh = torch.zeros((nx, ny, nz), dtype=particle_values.dtype, device=self.device)
        rho_mesh.index_put_(
            (self.x_indices, self.y_indices, self.z_indices),
            (
                particle_values[:]
                * self.interpolation_weights[self.shifts[0], :, 0]
                * self.interpolation_weights[self.shifts[1], :, 1]
                * self.interpolation_weights[self.shifts[2], :, 2]
            ),
            accumulate=True,
        )
        return rho_mesh

class DifferentiablePMEKSpace(torch.nn.Module):
    """
    Differentiable PME variant:
    - charge: standard scalar assignment to grid
    - dipole: assign vector P(r) to grid, then use rho_p(k) = i * k dot P(k)
    """

    def __init__(
        self,
        grid_space: Optional[float],
        alpha: float,
        interpolation_order: int = 7,
        norm_factor: float = 14.3998,
        interpolation_method: str = "P3M",
        self_interaction: bool = True,
        explicit_grid_size: Optional[Sequence[int]] = None,
        mesh_strategy: str = "smooth",
        smooth_primes: Tuple[int, ...] = (2, 3, 5),
        dipole_k_sign: float = -1.0,
        apply_influence_correction: bool = True,
        influence_power: float = 1.0,
        influence_eps: float = 1e-12,
        influence_max: Optional[float] = 1e6,
    ):
        super().__init__()
        if interpolation_method != "P3M":
            raise ValueError("Only interpolation_method='P3M' is supported.")
        if grid_space is None and explicit_grid_size is None:
            raise ValueError("Either grid_space or explicit_grid_size must be provided.")

        grid_space_value = float("nan") if grid_space is None else float(grid_space)
        self.register_buffer("grid_space", torch.tensor(grid_space_value, dtype=torch.float64))
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float64))
        self.register_buffer("norm_factor", torch.tensor(norm_factor, dtype=torch.float64))

        self.self_interaction = self_interaction
        self.interpolation_order = interpolation_order
        self.interpolator = P3MInterpolator(interpolation_order)
        self.explicit_grid_size = tuple(int(v) for v in explicit_grid_size) if explicit_grid_size is not None else None
        self.mesh_strategy = mesh_strategy
        self.smooth_primes = smooth_primes
        self.dipole_k_sign = float(dipole_k_sign)
        # MOD-2（影响函数/去卷积）：相关控制参数。
        self.apply_influence_correction = bool(apply_influence_correction)
        self.influence_power = float(influence_power)
        self.influence_eps = float(influence_eps)
        self.influence_max = None if influence_max is None else float(influence_max)

    @staticmethod
    def _sinc_pi(x: torch.Tensor) -> torch.Tensor:
        """
        sinc_pi(x) = sin(pi x) / (pi x), with stable x=0 branch.
        """
        pix = torch.pi * x
        return torch.where(torch.abs(x) < 1e-15, torch.ones_like(x), torch.sin(pix) / pix)

    def _compute_influence_factor(self, n1: torch.Tensor, n2: torch.Tensor, n3: torch.Tensor) -> torch.Tensor:
        """
        Deconvolution factor for assignment kernel:
            C(k) = 1 / |B(k)|^(2 * influence_power)
        with B(k) approximated as separable sinc^p in grid-index space.
        """
        # MOD-2（影响函数/去卷积）：使用可分离的 sinc^p 近似赋值核频域响应。
        nx, ny, nz = [int(v) for v in self.grid_size.tolist()]
        p = float(self.interpolation_order)

        xi1 = n1 / float(nx)
        xi2 = n2 / float(ny)
        xi3 = n3 / float(nz)

        b1 = self._sinc_pi(xi1).pow(p)
        b2 = self._sinc_pi(xi2).pow(p)
        b3 = self._sinc_pi(xi3).pow(p)

        b_sq = (
            b1[:, None, None].pow(2.0)
            * b2[None, :, None].pow(2.0)
            * b3[None, None, :].pow(2.0)
        )
        influence = 1.0 / torch.clamp(b_sq, min=self.influence_eps).pow(self.influence_power)
        if self.influence_max is not None:
            influence = torch.clamp(influence, max=self.influence_max)
        return influence

    def _compute_k_and_green(self, cell: torch.Tensor):
        # MOD-1（网格策略）：网格大小由 compute_mesh_size(...) 决定，
        # 可通过 strategy 与 explicit_grid_size 显式控制。
        self.grid_size = compute_mesh_size(
            cell,
            grid_space=float(self.grid_space.item()) if not torch.isnan(self.grid_space) else -1.0,
            explicit_grid_size=self.explicit_grid_size,
            strategy=self.mesh_strategy,
            smooth_primes=self.smooth_primes,
        )
        nx, ny, nz = [int(v) for v in self.grid_size.tolist()]

        if cell.is_cuda:
            self.icell = torch.linalg.inv_ex(cell)[0]
        else:
            self.icell = torch.linalg.inv(cell)

        reciprocal_cell = 2.0 * torch.pi * self.icell.T  # [3, 3], rows: reciprocal basis vectors
        b1, b2, b3 = reciprocal_cell[0], reciprocal_cell[1], reciprocal_cell[2]

        n1 = torch.fft.fftfreq(nx, d=1.0 / nx, device=self.device, dtype=cell.dtype)
        n2 = torch.fft.fftfreq(ny, d=1.0 / ny, device=self.device, dtype=cell.dtype)
        n3 = torch.fft.rfftfreq(nz, d=1.0 / nz, device=self.device, dtype=cell.dtype)

        k1 = n1[:, None] * b1[None, :]  # [nx, 3]
        k2 = n2[:, None] * b2[None, :]  # [ny, 3]
        k3 = n3[:, None] * b3[None, :]  # [nz//2+1, 3]

        k = k1[:, None, None, :] + k2[None, :, None, :] + k3[None, None, :, :]  # [nx, ny, nz//2+1, 3]
        k_sq = torch.sum(k * k, dim=-1)
        k_sq_safe = torch.where(k_sq == 0, torch.ones_like(k_sq), k_sq)

        green_k = (4.0 * torch.pi / k_sq_safe) * torch.exp(-k_sq_safe / (4.0 * self.alpha**2))
        if self.apply_influence_correction:
            # MOD-2（影响函数/去卷积）：在倒空间对 Green 核进行去卷积修正。
            influence = self._compute_influence_factor(n1, n2, n3)
            green_k = green_k * influence
        self.green_k = torch.where(k_sq == 0, torch.zeros_like(green_k), green_k)
        self.kvec = k

    def _compute_self_E_q(self, charges: torch.Tensor) -> torch.Tensor:
        return -(self.alpha / torch.pi**0.5) * torch.sum(charges**2)

    def _compute_self_E_d(self, dipoles: torch.Tensor) -> torch.Tensor:
        return -2.0 * (self.alpha**3 * torch.sum(dipoles**2) / (3.0 * torch.pi**0.5))

    def _reciprocal_energy_from_rho_k(self, cell: torch.Tensor, rho_real: torch.Tensor, rho_k: torch.Tensor) -> torch.Tensor:
        potential_k = rho_k * self.green_k
        potential_real = torch.fft.irfftn(
            potential_k,
            s=[int(v) for v in self.grid_size.tolist()],
            dim=(0, 1, 2),
            norm="forward",
        ).real
        dv = 1.0 / torch.abs(torch.det(cell))
        return 0.5 * torch.sum(rho_real * potential_real) * dv

    def forward(self, batch_data):
        self.device = batch_data["coordinate"].device
        datas = []
        split = [0] + list(torch.cumsum(batch_data["n_atoms"], dim=0))

        for i in range(len(split) - 1):
            r_i = batch_data["coordinate"][split[i] : split[i + 1]]
            cell_i = batch_data["cell"][i].squeeze()
            self._compute_k_and_green(cell_i)

            self.interpolator.bind_grid(self.grid_size)
            self.interpolator.prepare(r_i, self.icell)

            energy_self = torch.zeros((), dtype=r_i.dtype, device=r_i.device)
            rho_q_real = None
            rho_q_k = None
            rho_p_real = None
            rho_p_k = None

            if "charge_p" in batch_data:
                q_i = batch_data["charge_p"][split[i] : split[i + 1]]
                rho_q_real = self.interpolator.assign_scalar(q_i)
                rho_q_k = torch.fft.rfftn(rho_q_real, dim=(0, 1, 2), norm="backward")
                if self.self_interaction:
                    energy_self = energy_self + self._compute_self_E_q(q_i)

            if "dipole_pme_p" in batch_data:
                p_i = batch_data["dipole_pme_p"][split[i] : split[i + 1]]
                # MOD-3（偶极路径）：改为倒空间形式
                # rho_p(k) = i * sign * (k · P(k))，
                # 替代 pme.py 里旧的实空间 w_grad 链路。
                rho_p_k = torch.zeros_like(self.green_k, dtype=torch.complex128)
                for dim in range(3):
                    p_dim_mesh = self.interpolator.assign_scalar(p_i[:, dim])
                    p_dim_k = torch.fft.rfftn(p_dim_mesh, dim=(0, 1, 2), norm="backward")
                    rho_p_k = rho_p_k + self.kvec[..., dim] * p_dim_k
                rho_p_k = 1j * self.dipole_k_sign * rho_p_k
                rho_p_real = torch.fft.irfftn(
                    rho_p_k,
                    s=[int(v) for v in self.grid_size.tolist()],
                    dim=(0, 1, 2),
                    norm="backward",
                ).real
                if self.self_interaction:
                    energy_self = energy_self + self._compute_self_E_d(p_i)

            if rho_q_k is None and rho_p_k is None:
                energy_recip = torch.zeros((), dtype=r_i.dtype, device=r_i.device)
            else:
                if rho_q_k is None:
                    rho_total_k = rho_p_k
                    rho_total_real = rho_p_real
                elif rho_p_k is None:
                    rho_total_k = rho_q_k
                    rho_total_real = rho_q_real
                else:
                    rho_total_k = rho_q_k + rho_p_k
                    rho_total_real = rho_q_real + rho_p_real
                energy_recip = self._reciprocal_energy_from_rho_k(cell_i, rho_total_real, rho_total_k)

            total_energy = (energy_recip + energy_self) * self.norm_factor
            data = {"pot": total_energy}
            datas.append(data)
            
        pot = torch.stack([datas[i]["pot"] for i in range(len(datas))], dim=0)
        # pot = torch.cat(
        #     [
        #         (datas[i]["pot"] / batch_data["n_atoms"][i]).repeat(batch_data["n_atoms"][i])
        #         for i in range(len(datas))
        #     ],
        #     dim=0,
        # )
        return pot.squeeze()
