import torch
import torch.fft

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
            else:
                raise ValueError("Only `interpolation_order` from 1 to 5 are allowed")
        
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
        else:
            raise ValueError("Only `interpolation_order` from 1 to 5 are allowed")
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
    
    def __init__(self, grid_space, alpha, interpolation_order=4, norm_factor=1.0, interpolation_method='P3M', device='cpu', self_interaction=False):
        super().__init__()
        torch.set_printoptions(precision=6)
        self.register_buffer('grid_space', torch.tensor(grid_space, dtype=torch.float32, device=device))
        self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32, device=device))
        # 1/4\pi\epsilon_0, where \epsilon_0 is the vacuum permittivity
        # \epsilon_0 = 5.55263*10^{-3} e^2 eV^{-1} A^{-1}
        norm_factor = 14.3998
        self.register_buffer('norm_factor', torch.tensor(norm_factor, dtype=torch.float32, device=device))
        # when using a norm_factor = 1, all "charges" are scaled by sqrt(14.3998)
        self.device = device
        self.self_interaction = self_interaction
        self.interpolation_order = interpolation_order
        self.interpolator = InterpolationMethod(interpolation_method, interpolation_order)

    def funb(self, m_k):
        x, _ = self.interpolator._compute_1d_weights(torch.tensor(0), False)
        x = x[:-1]
        y = torch.stack([torch.exp(1j * 2.0 * torch.pi * i * m_k) for i in range(self.interpolation_order - 1)], dim=0)
        b_ = torch.sum(x.view(-1, 1, 1, 1, 1) * y, dim=0)
        return b_
    def _compute_green_function(self, cell):
        self.grid_size = get_mesh(cell, self.grid_space)
        nx, ny, nz = self.grid_size.tolist()
        
        if cell.is_cuda:
            # use function that does not synchronize with the CPU
            self.icell = torch.linalg.inv_ex(cell)[0]
        else:
            self.icell = torch.linalg.inv(cell)

        reciprocal_cell = 2 * torch.pi * self.icell.T
        bx = reciprocal_cell[0]
        by = reciprocal_cell[1]
        bz = reciprocal_cell[2]

        kx = bx * torch.fft.fftfreq(nx, d=1.0/nx, device=self.device).unsqueeze(-1)
        ky = by * torch.fft.fftfreq(ny, d=1.0/ny, device=self.device).unsqueeze(-1)
        kz = bz * torch.fft.rfftfreq(nz, d=1.0/nz, device=self.device).unsqueeze(-1)
        
        k = kx[:, None, None] + ky[None, :, None] + kz[None, None, :]

        # m_k = k / self.grid_size
        # print(f"m_k: {m_k}")
        # b_ = self.funb(m_k)
        # b = torch.exp(1j * 2.0 * torch.pi * (self.interpolation_order - 1) * m_k) / b_
        # b_sq = torch.sum(torch.abs(b) ** 2, dim=-1)
        k_sq = torch.sum(torch.abs(k) ** 2, dim=-1)
        k_sq_safe = torch.where(k_sq == 0, torch.ones_like(k_sq), k_sq)
        # Green Function in k-space
        green_k = (4 * torch.pi /  k_sq_safe * 
                  torch.exp(-k_sq_safe / (4 * self.alpha**2)))
        
        # k=0 term set to zero
        self.green_k = torch.where(k_sq == 0, 0.0, green_k)   # [nx, ny, nz//2+1]


    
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
            grid_rho = grid_rho_q + grid_rho_dipole
            # Reciprocal space energy
            energy_recip = self._compute_reciprocal_energy(cell_i, grid_rho)
            # Total energy
            total_energy = energy_recip + energy_self
            data['pot'] = total_energy * self.norm_factor
            datas.append(data)
        pot = torch.stack([datas[i]["pot"] for i in range(len(datas))], dim=0)
        return pot.squeeze()
