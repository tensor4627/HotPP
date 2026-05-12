from typing import Optional, Dict, List, Type, Any
from .base import AtomicModule
from ..loss import Loss, MissingValueLoss, ForceScaledLoss, MACEHuberLoss
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import logging
import numpy as np
from collections import defaultdict

log = logging.getLogger(__name__)


class LitAtomicModule(pl.LightningModule):

    def __init__(
        self,
        model: AtomicModule,
        p_dict: Dict,
    ):
        super().__init__()
        self.p_dict = p_dict
        self.model = model
        self.loss_calculator = self.get_loss_calculator()

        grad_prop = set(["forces", "virial", "stress", "spin_torques", "projected_fm", "magnetic_forces"])
        self.required_derivatives = (
            len(grad_prop.intersection(self.p_dict["Train"]["targetProp"])) > 0
        )
        # self.save_hyperparameters(ignore=['model'])

    def forward(
        self,
        batch_data: Dict[str, torch.Tensor],
        properties: Optional[List[str]] = None,
        create_graph: bool = True,
    ) -> Dict[str, torch.Tensor]:
        results = self.model(batch_data, properties, create_graph)
        return results

    def get_loss_calculator(self):
        train_dict = self.p_dict["Train"]
        target = train_dict["targetProp"]
        weight = train_dict["weight"]
        weights = {p: w for p, w in zip(target, weight)}
        if train_dict["allowMissing"]:
            # TODO: rewrite loss function
            if train_dict["forceScale"] > 0:
                raise Exception("Now forceScale not support allowMissing!")
            return MissingValueLoss(weights, loss_fn=F.mse_loss)
        elif train_dict["huberDelta"] > 0:
            return MACEHuberLoss(weights, huber_delta=train_dict["huberDelta"])
        else:
            if train_dict["forceScale"] > 0:
                return ForceScaledLoss(
                    weights, loss_fn=F.mse_loss, scaled=train_dict["forceScale"]
                )
            else:
                return Loss(weights, loss_fn=F.mse_loss)

    def training_step(self, batch, batch_idx):
        self.model(batch, self.p_dict["Train"]["targetProp"])
        loss, loss_dict = self.loss_calculator.get_loss(batch, verbose=True)
        # 训练：只记录当前 step 当前卡的值（实时显示，不跨卡同步）
        self.log("train_loss", loss, on_step=True, on_epoch=False)
        for prop in loss_dict:
            self.log(f"train_{prop}", loss_dict[prop], on_step=True, on_epoch=False)
        return loss

    def validation_step(self, batch, batch_idx):
        torch.set_grad_enabled(self.required_derivatives)
        # if 'charge' in self.p_dict['Model']['longRange']:
        #     batch_data = self.model(batch, self.p_dict["Train"]['targetProp'], create_graph=False)
        #     atomic_number = batch_data['atomic_number'].detach().cpu().numpy()
        #     charge = batch_data['charge_p'].detach().cpu().numpy()
        #     charge_dict = defaultdict(list)
        #     for z, q in zip(atomic_number, charge):
        #         charge_dict[str(z)].append(q)
        #     with open(f'validation_outputs_charge.txt', 'a') as f:
        #         f.write(f'epoch: {self.current_epoch}|')
        #         f.write(f'step: {self.trainer.global_step}|')
        #         f.write(f'batch:{batch_idx}\n')
        #         for i in charge_dict:
        #             charge_dict[i] = np.array(charge_dict[i])
        #             if len(charge_dict[i])>=20:
        #                 charge_dict[i] = np.random.choice(charge_dict[i], size=20, replace=False)
        #             f.write(f'{i}: {charge_dict[i]}\n')
        #     siteenergy = batch_data['site_energy_p'].detch().cpu().numpy()
        #     siteenergy_dict = defaultdict(list)
        #     for z, e in zip(atomic_number, siteenergy):
        #         siteenergy_dict[str(z)].append(e)
        #     with open(f'validation_outputs_siteenergy.txt', 'a') as f:
        #         f.write(f'epoch: {self.current_epoch}|')
        #         f.write(f'step: {self.trainer.global_step}|')
        #         f.write(f'batch:{batch_idx}\n')
        #         for i in siteenergy_dict:
        #             siteenergy_dict[i] = np.array(siteenergy_dict[i])
        #             # if len(charge_dict[i])>=20:
        #             # charge_dict[i] = np.random.choice(charge_dict[i], size=20, replace=False)
        #             f.write(f'{i}: {siteenergy_dict[i]}\n')
        # else:
        batch_data = self.model(batch, self.p_dict["Train"]["targetProp"], create_graph=False)
        if "energ_lr" in batch_data:
            from .ewald import Ewald
            from .pme import DifferentiablePME
            from .pme_kspace import DifferentiablePMEKSpace
            from .pme_realgrad import DifferentiablePMERealGrad

            alpha = 1.0 / ((2.0 ** 0.5) * 1.0)
            methods = {
                "ewald": Ewald(
                    dl=1.0,
                    sigma=1.0,
                    exponent=1,
                    compute_field=False,
                    self_interaction=True,
                    norm_factor = 1.0,
                ),
                "pme": DifferentiablePME(
                    grid_space=0.28,
                    alpha=alpha,
                    interpolation_order=7,
                    norm_factor = 1.0 / (2 * torch.pi),
                    self_interaction=True,
                ),
                "pme_kspace": DifferentiablePMEKSpace(
                    grid_space=0.28,
                    alpha=alpha,
                    interpolation_order=7,
                    self_interaction=True,
                    norm_factor = 1.0 / (2 * torch.pi),
                ),
                "pme_realgrad": DifferentiablePMERealGrad(
                    grid_space=0.28,
                    alpha=alpha,
                    interpolation_order=7,
                    self_interaction=True,
                    norm_factor = 1.0 / (2 * torch.pi),
                ),
            }
            coord_ref = batch_data["coordinate"]
            methods = {
                name: mod.to(device=coord_ref.device, dtype=coord_ref.dtype)
                for name, mod in methods.items()
            }

            n_atom = coord_ref.shape[0]
            pick = sorted(set([0, min(1, n_atom - 1), min(2, n_atom - 1), n_atom - 1]))
            charge_fix = batch_data["charge_p"].detach() if "charge_p" in batch_data else None
            dipole_fix = (
                batch_data["dipole_pme_p"].detach() if "dipole_pme_p" in batch_data else None
            )
            cell_fix = batch_data["cell"].detach()
            n_atoms_fix = batch_data["n_atoms"].detach()
            energy_short = (batch_data["energy_p"] - batch_data["energy_lr"]).detach().to(coord_ref.dtype)
            force_total_ref = batch_data.get("forces_p")
            if force_total_ref is not None:
                force_total_ref = force_total_ref.detach().to(coord_ref.dtype)

            eval_cache = {}
            for name, mod in methods.items():
                coord = coord_ref.detach().clone().requires_grad_(True)
                eval_batch = {
                    "coordinate": coord,
                    "cell": cell_fix,
                    "n_atoms": n_atoms_fix,
                }
                if charge_fix is not None:
                    eval_batch["charge_p"] = charge_fix.to(coord.dtype)
                if dipole_fix is not None:
                    eval_batch["dipole_pme_p"] = dipole_fix.to(coord.dtype)

                energy_lr = mod(eval_batch).to(coord.dtype)
                grad_lr = torch.autograd.grad(
                    energy_lr.sum(),
                    coord,
                    retain_graph=True,
                    create_graph=True,
                    allow_unused=True,
                )[0]
                force_lr = -grad_lr if grad_lr is not None else torch.zeros_like(coord)
                eval_cache[name] = {
                    "energy_lr": energy_lr.detach(),
                    "force_lr": force_lr.detach(),
                }

            ref_name = None
            lr_method_cfg = self.p_dict.get("Model", {}).get("longRange", {}).get("method", [])
            if isinstance(lr_method_cfg, str):
                lr_method_cfg = [lr_method_cfg]
            for candidate in ["ewald", "pme", "pme_kspace", "pme_realgrad"]:
                if candidate in eval_cache and any(candidate in str(m) for m in lr_method_cfg):
                    ref_name = candidate
                    break
            if ref_name is None:
                energy_lr_ref = batch_data["energy_lr"].detach().to(coord_ref.dtype).reshape(-1)
                ref_name = min(
                    eval_cache.keys(),
                    key=lambda k: torch.mean(
                        torch.abs(eval_cache[k]["energy_lr"].reshape(-1) - energy_lr_ref)
                    ).item(),
                )
            force_lr_ref = eval_cache[ref_name]["force_lr"]

            with open("energylr_forece.txt", "a", encoding="utf-8") as f:
                f.write("=" * 150 + "\n")
                f.write(
                    f"epoch={self.current_epoch} | step={self.trainer.global_step} | batch={batch_idx} | ref_method={ref_name}\n"
                )
                f.write(f"selected_atom_idx={pick}\n")
                for name in ["ewald", "pme", "pme_kspace", "pme_realgrad"]:
                    if name not in eval_cache:
                        continue
                    energy_lr = eval_cache[name]["energy_lr"].reshape(-1)
                    force_lr = eval_cache[name]["force_lr"]
                    energy_total = (energy_short + eval_cache[name]["energy_lr"]).reshape(-1)
                    if force_total_ref is not None:
                        force_total = force_total_ref + (force_lr - force_lr_ref)
                    else:
                        force_total = force_lr

                    f.write("-" * 150 + "\n")
                    f.write(f"[METHOD] {name}\n")
                    f.write("Structure energies:\n")
                    f.write("sid | E_lr | E_total\n")
                    for sid in range(energy_lr.numel()):
                        f.write(
                            f"{sid:3d} | {float(energy_lr[sid].cpu()): .10e} | {float(energy_total[sid].cpu()): .10e}\n"
                        )
                    f.write("Selected atom forces (Fx, Fy, Fz):\n")
                    f.write("atom | Fx_lr | Fy_lr | Fz_lr | Fx_total | Fy_total | Fz_total\n")
                    for atom_idx in pick:
                        fx_lr, fy_lr, fz_lr = force_lr[atom_idx].detach().cpu().tolist()
                        fx_t, fy_t, fz_t = force_total[atom_idx].detach().cpu().tolist()
                        f.write(
                            f"{atom_idx:4d} | {fx_lr: .10e} | {fy_lr: .10e} | {fz_lr: .10e} | "
                            f"{fx_t: .10e} | {fy_t: .10e} | {fz_t: .10e}\n"
                        )
        loss, loss_dict = self.loss_calculator.get_loss(batch, verbose=True)
        # 验证：全局聚合所有卡的结果（必须 sync_dist）
        self.log(
            "val_loss",
            loss,
            batch_size=batch["n_atoms"].shape[0],
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        for prop in loss_dict:
            self.log(
                f"val_{prop}",
                loss_dict[prop],
                batch_size=batch["n_atoms"].shape[0],
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

    def test_step(self, batch, batch_idx):
        torch.set_grad_enabled(self.required_derivatives)
        self.model(batch, self.p_dict["Train"]["targetProp"], create_graph=False)
        loss, loss_dict = self.loss_calculator.get_loss(batch, verbose=True)
        loss_dict["test_loss"] = loss
        self.log_dict(loss_dict)
        return loss_dict

    def get_optimizer(self):
        opt_dict = self.p_dict["Train"]["Optimizer"]
        decay_interactions = {}
        no_decay_interactions = {}
        embedding = {}
        readout = {}
        others = {}
        for name, param in self.model.named_parameters():
            if "equivalent" in name:
                if "weight" in name:
                    decay_interactions[name] = param
                else:
                    no_decay_interactions[name] = param
            else:
                if "embedding" in name:
                    embedding[name] = param
                elif "readout" in name:
                    readout[name] = param
                else:
                    others[name] = param
        log.debug(
            f"\nEquivalent weight: {list(decay_interactions.keys())}"
            f"\nEquivalent bias  : {list(no_decay_interactions.keys())}"
            f"\nEmbedding        : {list(embedding.keys())}"
            f"\nReadout          : {list(readout.keys())}"
            f"\nOthers           : {list(others.keys())}"
        )
        param_options = dict(
            params=[
                {
                    "name": "embedding",
                    "params": list(embedding.values()),
                    "weight_decay": 0.0,
                },
                {
                    "name": "interactions_decay",
                    "params": list(decay_interactions.values()),
                    "weight_decay": opt_dict["weightDecay"],
                },
                {
                    "name": "interactions_no_decay",
                    "params": list(no_decay_interactions.values()),
                    "weight_decay": 0.0,
                },
                {
                    "name": "readouts",
                    "params": list(readout.values()),
                    "weight_decay": 0.0,
                },
                {
                    "name": "others",
                    "params": list(others.values()),
                    "weight_decay": 0.0,
                },
            ],
            lr=opt_dict["learningRate"],
            amsgrad=opt_dict["amsGrad"],
        )

        if opt_dict["type"] == "Adam":
            return torch.optim.Adam(**param_options)
        elif opt_dict["type"] == "AdamW":
            return torch.optim.AdamW(**param_options)
        else:
            raise Exception("Unsupported optimizer: {}!".format(opt_dict["type"]))

    def get_lr_scheduler(self, optimizer):
        lr_dict = self.p_dict["Train"]["LrScheduler"]
        if lr_dict["type"] == "exponential":
            return torch.optim.lr_scheduler.ExponentialLR(
                optimizer=optimizer, gamma=lr_dict["gamma"]
            )
        elif lr_dict["type"] == "reduceOnPlateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer=optimizer,
                factor=lr_dict["lrFactor"],
                patience=lr_dict["patience"],
            )
            if isinstance(self.p_dict["Train"]["evalStepInterval"], int):
                lr_scheduler_config = {
                    "scheduler": scheduler,
                    "interval": "step",
                    "monitor": "val_loss",
                    "frequency": self.p_dict["Train"]["evalStepInterval"],
                }
            else:
                lr_scheduler_config = {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "monitor": "val_loss",
                    "frequency": self.p_dict["Train"]["evalEpochInterval"],
                }
            return lr_scheduler_config
        elif lr_dict["type"] == "constant":
            return None
        else:
            raise Exception("Unsupported LrScheduler: {}!".format(lr_dict["type"]))

    def configure_optimizers(self):
        optimizer = self.get_optimizer()
        scheduler = self.get_lr_scheduler(optimizer)
        if scheduler:
            return [optimizer], [scheduler]
        else:
            return [optimizer]

    # Learning rate warm-up
    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
        # update params
        optimizer.step(closure=optimizer_closure)

        # manually warm up lr without a scheduler
        if self.trainer.global_step < self.p_dict["Train"]["warmupSteps"]:
            lr_scale = min(
                1.0,
                float(self.trainer.global_step + 1)
                / self.p_dict["Train"]["warmupSteps"],
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_scale * self.p_dict["Train"]["Optimizer"]["learningRate"]

    # def lr_scheduler_step(self, scheduler, metric):
    #     scheduler.step(epoch=self.current_epoch)  # timm's scheduler need the epoch value
