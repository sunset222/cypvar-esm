"""
Datasets and collator used by `train_3task_cwcl.py`.

Public exports (only these three are imported by the training script):
    * MultiTaskVarDataset       — (wt_encoding, var_encoding, 3-target label) triples
    * TripletFromPairsDataset   — light wrapper over MultiTaskVarDataset that
                                    returns (wt, var, label) items directly; CWCL
                                    treats every other sample in the batch as a
                                    contrastive candidate, so no explicit anchor/
                                    positive/negative construction is needed
    * MultiTaskTripletCollator  — stacks the above into a batch usable by
                                    HuggingFace `Trainer` (keys: wt_input_ids,
                                    wt_attention_mask, var_input_ids,
                                    var_attention_mask, labels)
"""

import torch
from torch.utils.data import Dataset


class MultiTaskVarDataset(torch.utils.data.Dataset):
    """Per-sample (wild-type sequence, variant sequence, 3-target label) triples."""

    def __init__(self, encodings1, encodings2,
                 labels_task1, labels_task2, labels_task3):
        self.encodings1   = encodings1
        self.encodings2   = encodings2
        self.labels_task1 = labels_task1
        self.labels_task2 = labels_task2
        self.labels_task3 = labels_task3
        assert len(labels_task1) == len(labels_task2) == len(labels_task3)

    def __getitem__(self, idx):
        item1 = {k: torch.tensor(v[idx]) for k, v in self.encodings1.items()}
        item2 = {k: torch.tensor(v[idx]) for k, v in self.encodings2.items()}
        label = torch.tensor(
            [self.labels_task1[idx], self.labels_task2[idx], self.labels_task3[idx]],
            dtype=torch.float,
        )
        return item1, item2, label

    def __len__(self):
        return len(self.labels_task1)


class TripletFromPairsDataset(Dataset):
    """Return (wt, var, label) directly from a base pair dataset.

    CWCL treats every other in-batch sample as a candidate; no explicit
    positive/negative construction is required.
    """

    def __init__(self, base_dataset, wt_ids, repeat=1):
        self.base       = base_dataset
        self.wt_ids     = wt_ids
        self.repeat     = repeat
        self.index_list = list(range(len(base_dataset))) * repeat

    def __len__(self):
        return len(self.index_list)

    def __getitem__(self, idx):
        real_idx = self.index_list[idx]
        wt, var, y = self.base[real_idx]
        return wt, var, y


class MultiTaskTripletCollator(object):
    """Stack a batch of (wt, var, label) tuples for HuggingFace Trainer."""

    def __call__(self, data):
        wt_list  = [tp[0] for tp in data]
        var_list = [tp[1] for tp in data]
        y_list   = [tp[2] for tp in data]

        batch = {}

        def stack_block(prefix, lst):
            for k, v in lst[0].items():
                if isinstance(v, torch.Tensor):
                    batch[f'{prefix}{k}'] = torch.stack([f[k] for f in lst])

        stack_block('wt_',  wt_list)
        stack_block('var_', var_list)
        batch['labels'] = torch.stack([y.view(-1) for y in y_list])
        return batch
