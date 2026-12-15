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

    def on_fit_start(self):
        # A previous Trainer may have moved the owner to CPU during teardown.
        # Rebuild borrowed buffers/compiled state after this fit's placement.
        if hasattr(self, "_training_runtime"):
            del self._training_runtime
        self._batch_geometry = None

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        # Keep tiny CPU metadata only until the corresponding training or
        # validation step. This avoids a blocking D2H copy in prepare().
        self._batch_geometry = None
        acc = self.p_dict["Train"].get("acceleration", {})
        meta = None
        if (acc.get("mode") == "flash" and acc.get("longRange")
                and not torch.is_inference_mode_enabled() and isinstance(batch, dict)
                and "cell" in batch and batch["cell"].device.type == "cpu"
                and batch["n_atoms"].device.type == "cpu"):
            strain = any(p in self.p_dict["Train"]["targetProp"] for p in ("virial", "stress"))
            keys = ("n_atoms", "cell", "scaling") if strain else ("n_atoms", "cell")
            # A nonidentity strain needs the exact GPU cell used by the model,
            # including its rounding near reciprocal cutoff boundaries.
            if not strain or torch.equal(batch["scaling"], torch.eye(
                    3, dtype=batch["cell"].dtype, device="cpu").expand_as(batch["scaling"])):
                meta = (batch["n_atoms"].clone(), batch["cell"].clone())
        moved = super().transfer_batch_to_device(batch, device, dataloader_idx)
        if meta is not None and moved["cell"].dtype == meta[1].dtype:
            self._batch_geometry = meta, [(k, moved[k], moved[k]._version) for k in keys]
        return moved

    def _accelerated_loss(self, batch, *, validation=False):
        if not hasattr(self, "_training_runtime"):
            from ..training import TrainingRuntime
            acc = self.p_dict["Train"]["acceleration"]
            # Borrow parameters without registering another checkpoint subtree.
            object.__setattr__(self, "_training_runtime", TrainingRuntime(
                self.model, self.p_dict["Train"]["targetProp"], self.loss_calculator,
                mode=acc["mode"], compile_mode=acc.get("compileMode", "default"),
                long_range=acc.get("longRange", False), cuda_graph=acc.get("cudaGraph", False),
            ))
        pending = getattr(self, "_batch_geometry", None)
        self._batch_geometry = None
        host = None
        if pending is not None:
            meta, sources = pending
            if all(batch[k] is t and t._version == version for k, t, version in sources):
                host = meta
        result = self._training_runtime(batch, validation=validation, host=host)
        if validation:
            batch.update(self._training_runtime.last_predictions)
        return result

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
        acceleration = self.p_dict["Train"].get("acceleration", {})
        mode = acceleration.get("mode", "none")
        if mode == "none":
            self.model(batch, self.p_dict["Train"]["targetProp"])
            loss, loss_dict = self.loss_calculator.get_loss(batch, verbose=True)
        else:
            loss, loss_dict = self._accelerated_loss(batch)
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
        acc = self.p_dict["Train"].get("acceleration", {})
        if (acc.get("mode") == "flash" and acc.get("validation", False)
                and not torch.is_inference_mode_enabled()):
            loss, loss_dict = self._accelerated_loss(batch, validation=True)
        else:
            self.model(batch, self.p_dict["Train"]["targetProp"], create_graph=False)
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

        implementation = opt_dict.get("implementation", "auto")
        if implementation == "fused":
            param_options["fused"] = True
        elif implementation == "foreach":
            param_options["foreach"] = True
        elif implementation == "single":
            param_options["foreach"] = False
            param_options["fused"] = False
        elif implementation != "auto":
            raise ValueError("Optimizer implementation must be auto, single, foreach or fused")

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
