import torch
from torch.utils.data import default_collate


def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """

    if "data_object" in dataset_items[0]:
        return default_collate(dataset_items)

    return {
        "ts": dataset_items[0]["ts"],
        "xs": torch.stack([item["xs"] for item in dataset_items]),
        "regimes": torch.stack([item["regimes"] for item in dataset_items]),
    }
