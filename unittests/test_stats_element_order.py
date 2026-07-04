from hotpp.entrypoints.train import get_stats


class FakeDataset:
    all_elements = [13, 26]
    ground_energy = [-57.0, -3386.0]
    n_neighbor_mean = 1.0
    forces_std = 2.0
    _train_dataloader = None
    _valid_dataloader = None


def test_get_stats_reorders_dataset_ground_energy_to_requested_elements():
    data_dict = {
        "meta": None,
        "nNeighbor": None,
        "elements": [26, 13],
        "groundEnergy": None,
        "mean": None,
        "std": None,
    }

    ground_energy, _mean, _std, _n_neighbor, elements = get_stats(
        data_dict, FakeDataset()
    )

    assert elements == [26, 13]
    assert ground_energy == [-3386.0, -57.0]
