import torch


class Ewald:
    def __init__(
        self,
        dl=2.0,
        sigma=1.0,
        exponent=1,
        compute_field=False,
        remove_self_interaction=False,
        norm_factor=1.0,
    ):
        self.dl = dl
        self.exponent = exponent
        self.compute_field = compute_field
        self.remove_self_interaction = remove_self_interaction
        self.sigma = sigma
        self.twopi = 2 * torch.pi
        self.twopi_sq = self.twopi**2
        self.sigma_sq_half = self.sigma**2 / 2.0
        # 1/2\epsilon_0, where \epsilon_0 is the vacuum permittivity
        # \epsilon_0 = 5.55263*10^{-3} e^2 eV^{-1} A^{-1}
        # self.norm_factor = 90.0474
        self.norm_factor = norm_factor

        # when using a norm_factor = 1, all "charges" are scaled by sqrt(90.0474)
        # the external field is then scaled by sqrt(90.0474) = 9.48933
        self.k_sq_max = (self.twopi / self.dl) ** 2
        self.remove_self_interaction = remove_self_interaction
        self.exponent = exponent

    def compute_potential_realspace(self, batch_data, q):
        datas = []
        split = [0] + list(torch.cumsum(batch_data["n_atoms"], dim=0))
        batch_data = {"coordinate": batch_data["coordinate"]}
        for i in range(len(split) - 1):
            r_raw = batch_data["coordinate"][split[i] : split[i + 1]]
            q_i = q[split[i] : split[i + 1]]
            data = {
                "pot": torch.zeros(
                    1,
                    dtype=batch_data["coordinate"].dtype,
                    device=batch_data["coordinate"].device,
                ),
                "q_field": torch.zeros_like(q_i, dtype=q.dtype, device=q.device),
            }
            # Compute pairwise distances (norm of vector differences)
            r_ij = r_raw.unsqueeze(0) - r_raw.unsqueeze(1)
            r_ij_norm = torch.norm(r_ij, dim=-1)
            # print(r_ij_norm)

            # Error function scaling for long-range interactions
            convergence_func_ij = torch.special.erf(r_ij_norm / self.sigma / (2.0**0.5))
            # print(convergence_func_ij)

            # Compute inverse distance safely
            # [n_node, n_node]
            # r_p_ij = torch.where(r_ij_norm > 1e-3, 1.0 / r_ij_norm, 0.0) # this causes gradient issues
            epsilon = 1e-6
            r_p_ij = 1.0 / (r_ij_norm + epsilon)

            if q_i.dim() == 1:
                # [n_node, n_q]
                q_i = q_i.unsqueeze(1)

            # Compute potential energy
            n_node, n_q = q_i.shape
            # Use broadcasting to set diagonal elements to 0
            # mask = torch.ones(n_node, n_node, n_q, dtype=torch.int64, device=q.device)
            # diag_indices = torch.arange(n_node)
            # mask[diag_indices, diag_indices, :] = 0
            # [1, n_node, n_q] * [n_node, 1, n_q] * [n_node, n_node, 1] * [n_node, n_node, 1]
            pot_i = (
                torch.sum(
                    q_i.unsqueeze(0)
                    * q_i.unsqueeze(1)
                    * r_p_ij.unsqueeze(2)
                    * convergence_func_ij.unsqueeze(2)
                ).view(-1)
                / self.twopi
                / 2.0
            )

            q_field_i = torch.zeros_like(
                q_i, dtype=q_i.dtype, device=q_i.device
            )  # Field due to q
            # Compute field if requested
            if self.compute_field:
                # [n_node, 1 , n_q] * [n_node, n_node, 1] * [n_node, n_node, 1]
                q_field_i = (
                    torch.sum(
                        q_i.unsqueeze(1)
                        * r_p_ij.unsqueeze(2)
                        * convergence_func_ij.unsqueeze(2),
                        dim=0,
                    )
                    / self.twopi
                )

            # because this realspace sum already removed self-interaction, we need to add it back if needed
            if self.remove_self_interaction == False and self.exponent == 1:
                pot_i += torch.sum(q_i**2) / (self.sigma * self.twopi ** (3.0 / 2.0))
                q_field_i += q_i / (self.sigma * self.twopi ** (3.0 / 2.0)) * 2.0

            data["pot"] = pot_i * self.norm_factor
            data["q_field"] = q_field_i * self.norm_factor
            datas.append(data)
        pot = torch.stack([datas[i]["pot"] for i in range(len(datas))], dim=0)
        return pot.squeeze()

    def compute_potential_triclinic(self, batch_data):
        datas = []
        split = [0] + list(torch.cumsum(batch_data["n_atoms"], dim=0))

        for i in range(len(split) - 1):
            r_raw = batch_data["coordinate"][split[i] : split[i + 1]]

            data = {}
            cell_i = batch_data["cell"][i].squeeze()
            device = r_raw.device
            cell_inv = torch.linalg.inv(cell_i)
            G = (
                2 * torch.pi * cell_inv.T
            )  # Reciprocal lattice vectors [3,3], G = 2π(M^{-1}).T
            pot = 0
            # max Nk for each axis
            norms = torch.norm(cell_i, dim=1)
            Nk = [max(1, int(n.item() / self.dl)) for n in norms]
            n1 = torch.arange(-Nk[0], Nk[0] + 1, device=device)
            n2 = torch.arange(-Nk[1], Nk[1] + 1, device=device)
            n3 = torch.arange(-Nk[2], Nk[2] + 1, device=device)

            # Create nvec grid and compute k vectors
            nvec = torch.stack(
                torch.meshgrid(n1, n2, n3, indexing="ij"), dim=-1
            ).reshape(-1, 3)
            nvec = nvec.to(G.dtype)
            # kvec = G @ nvec
            kvec = (nvec @ G).to(device)  # [N_total, 3]

            # Apply k-space cutoff and filter
            k_sq = torch.sum(kvec**2, dim=1)
            mask = (k_sq > 0) & (k_sq <= self.k_sq_max)
            kvec = kvec[mask]  # [M, 3]
            k_sq = k_sq[mask]  # [M]
            nvec = nvec[mask]  # [M, 3]

            # Determine symmetry factors (handle hemisphere to avoid double-counting)
            # Include nvec if first non-zero component is positive
            non_zero = (nvec != 0).to(torch.int)
            first_non_zero = torch.argmax(non_zero, dim=1)
            sign = torch.gather(nvec, 1, first_non_zero.unsqueeze(1)).squeeze()
            hemisphere_mask = (sign > 0) | ((nvec == 0).all(dim=1))
            kvec = kvec[hemisphere_mask]
            k_sq = k_sq[hemisphere_mask]
            factors = torch.where((nvec[hemisphere_mask] == 0).all(dim=1), 1.0, 2.0)

            # Compute structure factor S(k), Σq*e^(ikr)
            k_dot_r = torch.matmul(r_raw, kvec.T)  # [n, M]
            exp_ikr = torch.exp(1j * k_dot_r)
            if "charge_p" in batch_data:
                q_i = batch_data["charge_p"][split[i] : split[i + 1]].unsqueeze(
                    -1
                )  # [n_node, 1]
                if self.remove_self_interaction:
                    pot -= torch.sum(q_i**2) / (self.sigma * (2 * torch.pi) ** 1.5)
                    print(
                        torch.sum(q_i**2)
                        / (self.sigma * (2 * torch.pi) ** 1.5)
                        * self.norm_factor
                        * self.twopi
                    )
            else:
                q_i = 0
            # print(q_i.shape, exp_ikr.shape)
            S_kq = torch.sum((q_i) * exp_ikr, dim=0)  # [M]
            if "dipole_pme_p" in batch_data:
                p_i = batch_data["dipole_pme_p"][split[i] : split[i + 1]]  # [n_node, 3]
                S_kp = torch.sum((torch.matmul(p_i, kvec.T)) * exp_ikr, dim=0)  # [M]
                if self.remove_self_interaction:
                    pot -= (
                        torch.sum(p_i * p_i)
                        / (3 * self.sigma**2)
                        / (self.sigma * (2 * torch.pi) ** 1.5)
                    )
                    print(
                        torch.sum(p_i * p_i)
                        / (3 * self.sigma**2)
                        / (self.sigma * (2 * torch.pi) ** 1.5)
                        * self.norm_factor
                        * self.twopi
                    )
            else:
                p_i = 0
                S_kp = 0

            S_k = S_kq + 1j * S_kp

            # Compute kfac,  exp(-σ^2/2 k^2) / k^2 for exponent = 1
            if self.exponent == 1:
                kfac = torch.exp(-self.sigma_sq_half * k_sq) / k_sq
            # elif self.exponent == 6:
            #     b_sq = k_sq * self.sigma_sq_half
            #     b = torch.sqrt(b_sq)
            #     kfac = -1.0 * k_sq**(3/2) * (
            #         torch.sqrt(torch.tensor(torch.pi)) * torch.special.erfc(b) +
            #         (1/(2*b**3) - 1/b) * torch.exp(-b_sq)
            #     )
            # elif self.exponent == "all":
            #     b_sq = k_sq * self.sigma_sq_half
            #     b = torch.sqrt(b_sq)
            #     kfac = -1.0 * k_sq**(3/2) * (
            #         torch.sqrt(torch.tensor(torch.pi)) * torch.special.erfc(b) +
            #         (1/(2*b**3) - 1/b) * torch.exp(-b_sq)
            #     ) + torch.exp(-self.sigma_sq_half * k_sq) / k_sq

            # Compute potential, (2π/volume)* sum(factors * kfac * |S(k)|^2)
            volume = torch.det(cell_i)
            pot += (factors * kfac * torch.abs(S_k) ** 2).sum() / volume
            # Compute electric field if needed
            q_field = torch.zeros_like(q_i, dtype=r_raw.dtype, device=device)
            if self.compute_field:
                sk_field = 2 * kfac * torch.conj(S_k)
                q_field = (factors * torch.real(exp_ikr * sk_field)).sum(dim=1) / volume

            # Remove self-interaction if applicable
            # if self.remove_self_interaction and self.exponent == 1:
            #     pot -= torch.sum(q_i**2) / (self.sigma * (2 * torch.pi)**1.5)
            #     print(torch.sum(q_i**2) / (self.sigma * (2 * torch.pi)**1.5))
            #     q_field -= q_i * (2 / (self.sigma * (2 * torch.pi)**1.5))
            data["pot"] = pot * self.norm_factor
            data["q_field"] = q_field.unsqueeze(1) * self.norm_factor
            datas.append(data)
        pot = torch.stack([datas[i]["pot"] for i in range(len(datas))], dim=0)
        return pot.squeeze()
