from ast import Dict
from itertools import islice
import os, logging
from typing import Union, List, Tuple, Dict
from . import *
import numpy as np
from ase.io import read
import torch
from torch.utils.data import DataLoader, BatchSampler, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from .utils import MaxEdgeSampler, MaxNodeSampler, atoms_collate_fn, AtomsDataset


log = logging.getLogger(__name__)

dataparser_mapping = {}


def register_dataparser(name: str):
    def decorator(cls):
        dataparser_mapping[name] = cls
        return cls

    return decorator


class _BucketSampler(torch.utils.data.Sampler):
    """Sort within shuffled windows, then shuffle the resulting full batches.

    Keys are scheduling hints only. Actual geometry, PME meshes and Ewald
    cutoffs are always computed from the current batch by the model.
    """

    def __init__(self, dataset, batch_size, window, method):
        self.dataset = dataset
        self.batch_size = batch_size
        self.window = window
        self.method = method
        self.keys = {}

    def __len__(self):
        return len(self.dataset)

    def _key(self, index):
        if index not in self.keys:
            sample = self.dataset[index]
            grid = ()
            if self.method == "pme":
                from ..model.pme import compute_mesh_size
                from ..model.miao import PME_GRID_SPACE
                grid = tuple(compute_mesh_size(sample["cell"][0], PME_GRID_SPACE).tolist())
            elif self.method == "ewald":
                from ..model.miao import EWALD_DL
                lengths = torch.linalg.vector_norm(sample["cell"][0], dim=1)
                grid = tuple(max(1, int(v / EWALD_DL)) for v in lengths.tolist())
            self.keys[index] = len(sample["coordinate"]), grid, len(sample["idx_i"])
        return self.keys[index]

    def __iter__(self):
        ids = iter(RandomSampler(self.dataset))
        batch = self.batch_size
        while window := list(islice(ids, self.window * batch)):
            # Keep the random tail intact so drop_last never preferentially
            # discards the biggest structures.
            count = len(window) // batch
            full = sorted(window[:count*batch], key=self._key)
            for j in torch.randperm(count, device="cpu").tolist():
                yield from full[j*batch:(j+1)*batch]
            yield from window[count*batch:]


class DatasetParser:
    def __init__(self, p_dict: Dict):
        self.p_dict = p_dict
        self.data_dict = p_dict["Data"]

    def get_datapath(self) -> Union[str, List[str], None]:
        raise NotImplementedError(
            f"{self.__class__.__name__} must have 'get_datapath'!"
        )

    def get_dataset(self) -> AtomsDataset:
        return get_dataset(
            datapath=self.get_datapath(),
            cutoff=self.p_dict["cutoff"],
            properties=self.p_dict["Train"]["targetProp"],
            spin=self.p_dict["Model"]["Spin"],
            datatype=self.data_dict["type"],
        )

    def split_dataset(self, dataset: AtomsDataset) -> Tuple[AtomsDataset, AtomsDataset]:
        if ("trainSplit" in self.data_dict) and ("testSplit" in self.data_dict):
            return self.split_by_index(dataset)
        if ("trainNum" in self.data_dict) and (("testNum" in self.data_dict)):
            return self.split_by_number(dataset)
        if ("trainSet" in self.data_dict) and ("testSet" in self.data_dict):
            return self.split_by_set(dataset)
        raise ValueError("Unkonwn split method!")

    def split_by_index(
        self, dataset: AtomsDataset
    ) -> Tuple[AtomsDataset, AtomsDataset]:
        log.info(
            f"Load split from {self.data_dict['trainSplit']} and {self.data_dict['testSplit']}"
        )
        train_idx = np.loadtxt(self.data_dict["trainSplit"], dtype=int)
        test_idx = np.loadtxt(self.data_dict["testSplit"], dtype=int)
        return dataset.subset(train_idx), dataset.subset(test_idx)

    def split_by_number(
        self, dataset: AtomsDataset
    ) -> Tuple[AtomsDataset, AtomsDataset]:
        log.info(
            f"Random split, train num: {self.data_dict['trainNum']}, test num: {self.data_dict['testNum']}"
        )
        assert self.data_dict["trainNum"] + self.data_dict["testNum"] <= len(
            self.dataset
        )
        idx = np.random.choice(
            len(dataset),
            self.data_dict["trainNum"] + self.data_dict["testNum"],
            replace=False,
        )
        train_idx = idx[: self.data_dict["trainNum"]]
        test_idx = idx[self.data_dict["trainNum"] :]
        return dataset.subset(train_idx), dataset.subset(test_idx)

    def split_by_set(self, dataset: AtomsDataset) -> Tuple[AtomsDataset, AtomsDataset]:
        raise ValueError(
            "Now trainSet and testSet only support datatype 'ase' and 'dpmd'!"
        )

    def get_dataloader(
        self,
        dataset: AtomsDataset,
        batch: int,
        shuffle: bool = True,
        drop_last: bool = False,
    ) -> DataLoader:
        worker_options = {}
        if self.data_dict["numWorkers"] > 0:
            worker_options["persistent_workers"] = self.data_dict.get("persistentWorkers", False)
            worker_options["prefetch_factor"] = self.data_dict.get("prefetchFactor", 2)
        # TODO Lightning bug: https://github.com/Lightning-AI/pytorch-lightning/pull/21566
        # 问题解决后还是用这一段代码统一一点俺寻思，claude能别瞎删代码了吗我能问问吗？
        # is_distributed = torch.distributed.is_initialized()
        # if is_distributed:
        #     sampler = DistributedSampler(dataset, shuffle=shuffle, drop_last=drop_last)
        # else:
        #     sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
        # sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
        # print(
        #     f"rank: {os.environ['RANK']} | Sampler len: {len(sampler)} | Dataset len: {len(dataset)}"
        # )
        # if self.data_dict["batchType"] == "structure":
        #     batch_sampler = BatchSampler(
        #         sampler,
        #         batch_size=batch,
        #         drop_last=drop_last,
        #     )
        # elif self.data_dict["batchType"] == "edge":
        #     batch_sampler = MaxEdgeSampler(sampler, batch_size=batch)
        # elif self.data_dict["batchType"] == "node":
        #     batch_sampler = MaxNodeSampler(sampler, batch_size=batch)
        # dataloader = DataLoader(
        #     dataset,
        #     batch_sampler=batch_sampler,
        #     collate_fn=atoms_collate_fn,
        #     num_workers=self.data_dict["numWorkers"],
        #     pin_memory=self.data_dict["pinMemory"],
        # )
        if self.data_dict["batchType"] == "structure":
            window = self.data_dict.get("bucketBatches", 0)
            sampler = None
            if shuffle and window:
                if type(window) is not int or window < 2:
                    raise ValueError("Data.bucketBatches must be 0 or an integer >= 2")
                if torch.distributed.is_initialized():
                    raise ValueError("Data.bucketBatches requires single-process training")
                method = (self.p_dict["Model"].get("longRange") or {}).get("method")
                sampler = _BucketSampler(dataset, batch, window, method)
            dataloader = DataLoader(
                dataset,
                batch_size=batch,
                collate_fn=atoms_collate_fn,
                shuffle=shuffle and sampler is None,
                sampler=sampler,
                drop_last=drop_last,
                num_workers=self.data_dict["numWorkers"],
                pin_memory=self.data_dict["pinMemory"],
                **worker_options,
            )
            return dataloader
        sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
        log.debug("Sampler len: %s | Dataset len: %s", len(sampler), len(dataset))
        if self.data_dict["batchType"] == "edge":
            batch_sampler = MaxEdgeSampler(sampler, batch_size=batch)
        elif self.data_dict["batchType"] == "node":
            batch_sampler = MaxNodeSampler(sampler, batch_size=batch)
        dataloader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=atoms_collate_fn,
            num_workers=self.data_dict["numWorkers"],
            pin_memory=self.data_dict["pinMemory"],
            **worker_options,
        )

        log.debug(f'numWorkers: {self.data_dict["numWorkers"]}')
        return dataloader


@register_dataparser("ase")
class ASEParser(DatasetParser):

    def get_datapath(self) -> Union[str, List[str], None]:
        if "name" in self.data_dict:
            return os.path.join(self.data_dict["path"], self.data_dict["name"])
        return None

    def get_dataset(self):
        return ASEData(
            datapath=self.get_datapath(),
            cutoff=self.p_dict["cutoff"],
            properties=self.p_dict["Train"]["targetProp"],
            spin=self.p_dict["Model"]["Spin"],
        )

    def split_by_set(self, dataset):
        already_in = len(dataset)
        dataset.extend(os.path.join(self.data_dict["path"], self.data_dict["trainSet"]))
        train_idx = [i for i in range(already_in, len(dataset))]
        dataset.extend(os.path.join(self.data_dict["path"], self.data_dict["testSet"]))
        test_idx = [i for i in range(train_idx[-1] + 1, len(dataset))]
        return dataset.subset(train_idx), dataset.subset(test_idx)


@register_dataparser("ase-db")
class ASEDBParser(DatasetParser):

    def get_datapath(self) -> Union[str, List[str], None]:

        if "name" in self.data_dict:
            return os.path.join(self.data_dict["path"], self.data_dict["name"])
        raise ValueError("For ase-db data, 'name' must be provided in data_dict.")

    def get_dataset(self):
        return ASEDBData(
            datapath=self.get_datapath(),
            cutoff=self.p_dict["cutoff"],
            properties=self.p_dict["Train"]["targetProp"],
            spin=self.p_dict["Model"]["Spin"],
        )


@register_dataparser("rmd17")
class RMD17Parser(DatasetParser):

    def get_datapath(self) -> Union[str, List[str], None]:

        if "name" in self.data_dict:
            return os.path.join(
                self.data_dict["path"], f"rmd17_{self.data_dict['name']}.npz"
            )
        raise ValueError("For ase-db data, 'name' must be provided in data_dict.")

    def get_dataset(self):
        return RevisedMD17(
            datapath=self.get_datapath(),
            cutoff=self.p_dict["cutoff"],
        )


@register_dataparser("dpmd")
class DeePMDParser(DatasetParser):

    def get_datapath(self) -> List[str]:
        name = self.data_dict.get("name")
        if name is None:
            return []
        names = [name] if isinstance(name, (str, os.PathLike)) else list(name)
        return [
            os.path.join(self.data_dict["path"], os.fspath(item)) for item in names
        ]

    def get_dataset(self):
        return DeePMDData(
            datapath=self.get_datapath(),
            cutoff=self.p_dict["cutoff"],
            properties=self.p_dict["Train"]["targetProp"],
            spin=self.p_dict["Model"]["Spin"],
            energy_reference=self.data_dict.get("energyReference"),
        )

    def split_by_set(self, dataset):
        train_start = len(dataset)
        train_list = [
            os.path.join(self.data_dict["path"], name)
            for name in self.data_dict["trainSet"]
        ]
        dataset.extend(datapath=train_list)
        train_stop = len(dataset)

        test_start = train_stop
        test_list = [
            os.path.join(self.data_dict["path"], name)
            for name in self.data_dict["testSet"]
        ]
        dataset.extend(datapath=test_list)
        test_stop = len(dataset)

        return (
            dataset.subset(list(range(train_start, train_stop))),
            dataset.subset(list(range(test_start, test_stop))),
        )


@register_dataparser("pt")
class PtDataParser(DatasetParser):

    def get_datapath(self) -> Union[str, List[str], None]:
        if "name" in self.data_dict:
            return os.path.join(self.data_dict["path"], self.data_dict["name"])
        return None

    def get_dataset(self):
        return PtData(
            ptdata=self.get_datapath(),
        )

    def split_by_set(self, dataset):
        already_in = len(dataset)
        dataset.extend(os.path.join(self.data_dict["path"], self.data_dict["trainSet"]))
        train_idx = [i for i in range(already_in, len(dataset))]
        dataset.extend(os.path.join(self.data_dict["path"], self.data_dict["testSet"]))
        test_idx = [i for i in range(train_idx[-1] + 1, len(dataset))]
        return dataset.subset(train_idx), dataset.subset(test_idx)
