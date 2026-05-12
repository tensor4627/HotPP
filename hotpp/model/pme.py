import torch
import torch.fft
from typing import Optional, Sequence, Tuple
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

def get_mesh(cell: torch.Tensor, grid_space: float):

    basis_norms = torch.linalg.norm(cell, dim=1)
    ns_approx = basis_norms / grid_space
    ns_actual_approx = 2 * ns_approx + 1  # actual number of mesh points

    # ns = [nx, ny, nz], closest power of 2 (helps for FT efficiency)
    return torch.tensor(2).pow(torch.ceil(torch.log2(ns_actual_approx)).long())

class InterpolationMethod():
    def __init__(self, method: str, interpolation_order: int):
        if method not in ['P3M']:
            raise ValueError("Only `method` `P3M` are allowed")
        self.method = method
        self.interpolation_order = interpolation_order
    
    def newer(self, grid_size: torch.Tensor):
        self.grid_size = grid_size
        self.device = grid_size.device

    def _compute_1d_weights(self, x: torch.Tensor, grad: bool) -> torch.Tensor:
        if self.method == "P3M":
            return self._compute_1d_weights_P3M(x, grad)
        raise ValueError("Only `method` `P3M` are allowed")

    def _compute_1d_weights_P3M(self, x: torch.Tensor, grad: bool) -> torch.Tensor:
        """
        Generate the smooth interpolation weights used to smear the particles onto a
        mesh.

        The details of the method are described in
        `J. Chem. Phys. 109, 7678–7693 (1998) <https://doi.org/10.1063/1.477414>`_

        :param x: torch.tensor of shape ``(n,)``
            Set of relative positions in the interval [-1/2, 1/2].

        :return: torch.tensor of shape ``(interpolation_order, n)``
            Interpolation weights
        """
        # Compute weights based on the given interpolation_order
        w_grad = None
        if grad:
            if self.interpolation_order == 1:
                w_grad = torch.zeros(
                    (1, x.shape[0], x.shape[1]), dtype=x.dtype, device=self.device
                )
            elif self.interpolation_order == 2:
                w_grad = torch.stack([torch.tensor(- 1), torch.tensor(1)]).view(2, 1, 1).repeat(1, x.shape[0], x.shape[1])
            elif self.interpolation_order == 3:
                w_grad = torch.stack(
                    [
                        1 / 2 * (- 1 + 2 * x),
                        - 2 * x,
                        1 / 2 * (1 + 2 * x),
                    ]
                )
            elif self.interpolation_order == 4:
                x2 = x.pow(2)
                w_grad = torch.stack(
                    [
                        1 / 8 * (- 1 + 4 * x - 4 * x2),
                        1 / 8 * (- 5 - 4 * x + 12 * x2),
                        1 / 8 * (5 - 4 * x - 12 * x2),
                        1 / 8 * (1 + 4 * x + 4 * x2),
                    ]
                )
            elif self.interpolation_order == 5:
                x2 = x.pow(2)
                x3 = x.pow(3) 
                w_grad =  torch.stack(
                    [
                        1 / 48 * (- 1 + 6 * x - 12 * x2 + 8 * x3),
                        1 / 24 * (- 11 + 12 * x + 12 * x2 - 16 * x3),
                        1 / 4 * (- 5 * x + 4 * x3),
                        1 / 24 * (11 + 12 * x - 12 * x2 - 16 * x3),
                        1 / 48 * (1 + 6 * x + 12 * x2 + 8 * x3),
                    ]
                )
            elif self.interpolation_order == 6:
                x2 = x.pow(2)
                x3 = x.pow(3)
                x4 = x.pow(4)
                w_grad =  torch.stack(
                    [
                        1 / 384 * (- 1 + 8 * x - 24 * x2 + 32 * x3 - 16 * x4),
                        1 / 384 * (- 75 + 168 * x - 72 * x2 - 96 * x3 + 80 * x4),
                        1 / 192 * (- 77 - 88 * x + 168 * x2 + 32 * x3 - 80 * x4),
                        1 / 192 * (77 - 88 * x - 168 * x2 + 32 * x3 + 80 * x4),
                        1 / 384 * (75 + 168 * x + 72 * x2 - 96 * x3 - 80 * x4),
                        1 / 384 * (1 + 8 * x + 24 * x2 + 32 * x3 + 16 * x4),
                    ]
                )
            elif self.interpolation_order == 7:
                x2 = x.pow(2)
                x3 = x.pow(3)
                x4 = x.pow(4)
                x5 = x.pow(5)
                w_grad =  torch.stack(
                    [
                        1 / 46080 * (- 12 + 120 * x - 480 * x2 + 960 * x3 - 960 * x4 + 384 * x5),
                        1 / 23040 * (- 1416 + 4440 * x - 4800 * x2 + 960 * x3 + 1920 * x4 - 1152 * x5),
                        1 / 4608 * (- 1734 + 948 * x + 2064 * x2 - 1632 * x3 - 480 * x4 + 576 * x5),
                        1 / 1152 * (- 924 * x + 672 * x3 - 192 * x5),
                        1 / 4608 * (1734 + 948 * x - 2064 * x2 - 1632 * x3 + 480 * x4 + 576 * x5),
                        1 / 23040 * (1416 + 4440 * x + 4800 * x2 + 960 * x3 - 1920 * x4 - 1152 * x5),
                        1 / 46080 * (12 + 120 * x + 480 * x2 + 960 * x3 + 960 * x4 + 384 * x5),
                    ]
                )
            else:
                raise ValueError("Only `interpolation_order` from 1 to 7 are allowed")
        
        if self.interpolation_order == 1:
            w = torch.ones(
                (1, x.shape[0], x.shape[1]), dtype=x.dtype, device=self.device
            )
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
            w =  torch.stack(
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
            w =  torch.stack(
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
            w =  torch.stack(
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
            raise ValueError("Only `interpolation_order` from 1 to 7 are allowed")
        return w, w_grad


    def compute_weights(self, positions: torch.Tensor, icell: torch.Tensor, grad: bool):
        # Compute positions relative to the mesh basis vectors
        positions_rel = self.grid_size * torch.matmul(positions, icell)
        # Calculate positions and distances based on interpolation nodes
        even = self.interpolation_order % 2 == 0
        if even:
            positions_rel_idx = torch.floor(positions_rel).long()
            offsets = positions_rel - (positions_rel_idx + 1 / 2)
        else:
            positions_rel_idx = torch.round(positions_rel).long()
            offsets = positions_rel - positions_rel_idx

        self.interpolation_weights, self.interpolation_weights_grad = self._compute_1d_weights(offsets, grad)
        # print("################", self.interpolation_weights_grad)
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

        # Generate shifts for x, y, z axes and flatten for indexing
        x_shifts, y_shifts, z_shifts = torch.meshgrid(
            torch.arange(self.interpolation_order, device=self.device),
            torch.arange(self.interpolation_order, device=self.device),
            torch.arange(self.interpolation_order, device=self.device),
            indexing="ij",
        )
        self.shifts = torch.stack([x_shifts.flatten(), y_shifts.flatten(),z_shifts.flatten()])

        # Generate a flattened representation of all the indices
        # of the mesh points on which we wish to interpolate the
        # density.
        self.x_indices = indices_to_interpolate[self.shifts[0], :, 0]
        self.y_indices = indices_to_interpolate[self.shifts[1], :, 1]
        self.z_indices = indices_to_interpolate[self.shifts[2], :, 2]

    def points_to_mesh(self, particle_weights: torch.Tensor, icell: torch.Tensor) -> torch.Tensor:
        nx = int(self.grid_size[0])
        ny = int(self.grid_size[1])
        nz = int(self.grid_size[2])
        rho_mesh = torch.zeros(
            (nx, ny, nz), dtype=particle_weights.dtype, device=self.device
        )
        if len(particle_weights.shape) == 1:

            rho_mesh.index_put_(
                (self.x_indices, self.y_indices, self.z_indices),
                (
                    particle_weights[:]
                    * self.interpolation_weights[self.shifts[0], :, 0]
                    * self.interpolation_weights[self.shifts[1], :, 1]
                    * self.interpolation_weights[self.shifts[2], :, 2]
                ),
                accumulate=True,
            )
        else:
            for i in range(3):
                dim = [0, 1, 2]
                dim.remove(i)
                # print("###############", self.shifts)
                # print(self.shifts[0])
                rho_mesh.index_put_(
                    (self.x_indices, self.y_indices, self.z_indices),
                    (
                        self.grid_size[i]
                        * torch.matmul(particle_weights, icell[:, i].view(-1))
                        * self.interpolation_weights_grad[self.shifts[i], :, i]
                        * self.interpolation_weights[self.shifts[dim[0]], :, dim[0]]
                        * self.interpolation_weights[self.shifts[dim[1]], :, dim[1]]
                    ),
                    accumulate=True,
                )

        return rho_mesh # [nx, ny, nz]
    
class DifferentiablePME(torch.nn.Module):
    """
    Differentiable PME
    """
    
    def __init__(
            self,
            grid_space,
            alpha,
            interpolation_order=4,
            norm_factor=1.0,
            interpolation_method='P3M',
            self_interaction=False,

            explicit_grid_size: Optional[Sequence[int]] = None,
            mesh_strategy: str = "smooth",
            smooth_primes: Tuple[int, ...] = (2, 3, 5),
            apply_influence_correction: bool = True,
            influence_power: float = 1.0,
            influence_eps: float = 1e-12,
            influence_max: Optional[float] = 1e6,):
        super().__init__()
        torch.set_printoptions(precision=6)
        self.register_buffer('grid_space', torch.tensor(grid_space, dtype=torch.float32))
        self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32))
        # 1/4\pi\epsilon_0, where \epsilon_0 is the vacuum permittivity
        # \epsilon_0 = 5.55263*10^{-3} e^2 eV^{-1} A^{-1}
        # norm_factor = 14.3998
        norm_factor = 1.0 / (2 * torch.pi)
        self.register_buffer('norm_factor', torch.tensor(norm_factor, dtype=torch.float32))
        # when using a norm_factor = 1, all "charges" are scaled by sqrt(14.3998)
        self.self_interaction = self_interaction
        self.interpolation_order = interpolation_order
        self.interpolator = InterpolationMethod(interpolation_method, interpolation_order)

        self.explicit_grid_size = tuple(int(v) for v in explicit_grid_size) if explicit_grid_size is not None else None
        self.mesh_strategy = mesh_strategy
        self.smooth_primes = smooth_primes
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

    def _compute_green_function(self, cell: torch.Tensor):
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
        # self.kvec = k

    # def _compute_green_function(self, cell):
    #     self.grid_size = get_mesh(cell, self.grid_space)
    #     nx, ny, nz = self.grid_size.tolist()
        
    #     if cell.is_cuda:
    #         # use function that does not synchronize with the CPU
    #         self.icell = torch.linalg.inv_ex(cell)[0]
    #     else:
    #         self.icell = torch.linalg.inv(cell)

    #     reciprocal_cell = 2 * torch.pi * self.icell.T
    #     bx = reciprocal_cell[0]
    #     by = reciprocal_cell[1]
    #     bz = reciprocal_cell[2]

    #     n1 = torch.fft.fftfreq(nx, d=1.0/nx, device=self.device).unsqueeze(-1)
    #     n2 = torch.fft.fftfreq(ny, d=1.0/ny, device=self.device).unsqueeze(-1)
    #     n3 = torch.fft.rfftfreq(nz, d=1.0/nz, device=self.device).unsqueeze(-1)
        
    #     kx = n1 * bx
    #     ky = n2 * by
    #     kz = n3 * bz
    #     k = kx[:, None, None] + ky[None, :, None] + kz[None, None, :]

    #     # m_k = k / self.grid_size
    #     # print(f"m_k: {m_k}")
    #     # b_ = self.funb(m_k)
    #     # b = torch.exp(1j * 2.0 * torch.pi * (self.interpolation_order - 1) * m_k) / b_
    #     # b_sq = torch.sum(torch.abs(b) ** 2, dim=-1)
    #     k_sq = torch.sum(torch.abs(k) ** 2, dim=-1)
    #     k_sq_safe = torch.where(k_sq == 0, torch.ones_like(k_sq), k_sq)
    #     # Green Function in k-space
    #     green_k = (4 * torch.pi /  k_sq_safe * 
    #               torch.exp(-k_sq_safe / (4 * self.alpha**2)))
    #     if self.apply_influence_correction:
    #         # MOD-2（影响函数/去卷积）：在倒空间对 Green 核进行去卷积修正。
    #         influence = self._compute_influence_factor(n1, n2, n3)
    #         green_k = green_k * influence
    #     self.green_k = torch.where(k_sq == 0, torch.zeros_like(green_k), green_k)
    #     # k=0 term set to zero
    #     self.green_k = torch.where(k_sq == 0, 0.0, green_k)   # [nx, ny, nz//2+1]


    
    def _assign_charges_to_grid(self, positions, charges):
        """Distribute the charges to the grid"""
        if len(charges.shape) == 1:
            grad = False
        else:
            grad = True
        _ = self.interpolator.newer(self.grid_size)
        _ = self.interpolator.compute_weights(positions, self.icell, grad)
        rho_mesh = self.interpolator.points_to_mesh(particle_weights=charges, icell=self.icell)

        return rho_mesh
    
    def _compute_reciprocal_energy(self, cell, grid_charge):
        
        # 3D FFT
        charge_k = torch.fft.rfftn(grid_charge, dim=(0, 1, 2), norm="backward")  # [nx, ny, nz//2+1]
        # Green Function
        potential_k = charge_k * self.green_k   # [nx, ny, nz//2+1]

        # IFFT
        potential_real = torch.fft.irfftn(potential_k, s=self.grid_size.tolist(), dim=(0, 1, 2), norm="forward")

        # Energy calculation
        # dv = torch.abs(torch.det(cell)) / torch.prod(self.grid_size.float())
        dv = 1 / torch.abs(torch.det(cell))
        energy_recip = 0.5 * torch.sum(grid_charge * potential_real, dim=(0, 1, 2)) * dv


        return energy_recip
    
    def _compute_self_E_q(self, charges):
        energy_self = - (self.alpha / torch.pi ** 0.5) * torch.sum(charges ** 2)
        return energy_self
    
    def _compute_self_E_d(self, dipoles):
        energy_self = - 2 * (self.alpha**3 * torch.sum(dipoles ** 2) / (3 * torch.pi ** 0.5))
        return energy_self
    
    def forward(self, batch_data):
        """
        Args:
            
        Returns:
            energy: [batch_size] 
        """
        self.device = batch_data['coordinate'].device
        datas = []
        split = [0] + list(torch.cumsum(batch_data['n_atoms'], dim=0))
        for i in range(len(split) - 1):
            r_i = batch_data['coordinate'][split[i]:split[i+1]]   # [n_node, 3]
            grid_rho_q, grid_rho_dipole = torch.tensor(0.0), torch.tensor(0.0)
            energy_self = 0.0
            cell_i = batch_data['cell'][i].squeeze()    # [3, 3]
            data = {}
            # Green Function
            _= self._compute_green_function(cell_i)

            if 'charge_p' in batch_data:
                q_i = batch_data['charge_p'][split[i]:split[i+1]]    # [n_node,]
                grid_rho_q = self._assign_charges_to_grid(r_i, q_i)
                if self.self_interaction:
                    energy_self += self._compute_self_E_q(q_i)
            if 'dipole_pme_p' in batch_data:
                dipole_i = batch_data['dipole_pme_p'][split[i]:split[i+1]]
                grid_rho_dipole = self._assign_charges_to_grid(r_i, dipole_i)
                if self.self_interaction:
                    energy_self += self._compute_self_E_d(dipole_i)


            # Distribute the charges to the grid
            # print("grid_rho_q", grid_rho_q.shape, "grid_rho_dipole", grid_rho_dipole.shape)
            grid_rho = grid_rho_q + grid_rho_dipole
            # Reciprocal space energy
            energy_recip = self._compute_reciprocal_energy(cell_i, grid_rho)
            # Total energy
            total_energy = energy_recip + energy_self
            data['pot'] = total_energy * self.norm_factor
            datas.append(data)
        pot = torch.stack([datas[i]["pot"] for i in range(len(datas))], dim=0)
        # pot = torch.cat([(datas[i]["pot"] / batch_data["n_atoms"][i]).repeat(batch_data["n_atoms"][i]) for i in range(len(datas))], dim=0)
        return pot.squeeze()
