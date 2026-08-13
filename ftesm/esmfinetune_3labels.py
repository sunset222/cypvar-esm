import torch




class VarDataset(torch.utils.data.Dataset):
    def __init__(self, encodings1, encodings2, labels):
        self.encodings1 = encodings1
        self.encodings2 = encodings2
        self.labels = labels

    def __getitem__(self, idx):
        item1 = {key: torch.tensor(val[idx]) for key, val in self.encodings1.items()}
        item2 = {key: torch.tensor(val[idx]) for key, val in self.encodings2.items()}
        label = torch.tensor(self.labels[idx])
        return (item1, item2, label)

    def __len__(self):
        return len(self.labels)
    
    
                                                                                 
class VarCollator(object):
    def __init__(self):
        """
        Collator for data
        """
        None
        

    def __call__(self, data):

        seq1 = [tp[0] for tp in data]
        seq2 = [tp[1] for tp in data]
        labels = [tp[2] for tp in data]
        
        batch = {}
        for k, v in seq1[0].items():
            if k not in ("label", "label_ids") and v is not None and not isinstance(v, str):
                if isinstance(v, torch.Tensor):
                    batch["seq1_"+k] = torch.stack([f[k] for f in seq1])
               
                
        for k, v in seq2[0].items():
            if k not in ("label", "label_ids") and v is not None and not isinstance(v, str):
                if isinstance(v, torch.Tensor):
                    batch["seq2_"+k] = torch.stack([f[k] for f in seq2])
      

        batch['labels'] = torch.FloatTensor(labels)
        
        return batch
import torch
class MultiTaskVarDataset(torch.utils.data.Dataset):
    def __init__(self, encodings1, encodings2, labels_task1, labels_task2, labels_task3,
                 labels_task4=None, labels_task5=None, labels_task6=None):
        self.encodings1 = encodings1
        self.encodings2 = encodings2
        self.labels_task1 = labels_task1
        self.labels_task2 = labels_task2
        self.labels_task3 = labels_task3
        self.labels_task4 = labels_task4
        self.labels_task5 = labels_task5
        self.labels_task6 = labels_task6
        assert len(labels_task1) == len(labels_task2)

    def __getitem__(self, idx):
        item1 = {key: torch.tensor(val[idx]) for key, val in self.encodings1.items()}
        item2 = {key: torch.tensor(val[idx]) for key, val in self.encodings2.items()}
        tasks = [self.labels_task1[idx], self.labels_task2[idx], self.labels_task3[idx]]
        if self.labels_task4 is not None:
            tasks.append(self.labels_task4[idx])
        if self.labels_task5 is not None:
            tasks.append(self.labels_task5[idx])
        if self.labels_task6 is not None:
            tasks.append(self.labels_task6[idx])
        label = torch.tensor(tasks, dtype=torch.float)
        return (item1, item2, label)

    def __len__(self):
        return len(self.labels_task1)
    
class MultiTaskVarCollator(object):
    def __init__(self):
        """
        Collator for multi-task data
        """
        pass
        
    def __call__(self, data):
        seq1 = [tp[0] for tp in data]
        seq2 = [tp[1] for tp in data]
        labels = [tp[2] for tp in data]  # Each label is now a tensor of shape [2]
        
        batch = {}
        for k, v in seq1[0].items():
            if k not in ("label", "label_ids") and v is not None and not isinstance(v, str):
                if isinstance(v, torch.Tensor):
                    batch["seq1_"+k] = torch.stack([f[k] for f in seq1])
               
                
        for k, v in seq2[0].items():
            if k not in ("label", "label_ids") and v is not None and not isinstance(v, str):
                if isinstance(v, torch.Tensor):
                    batch["seq2_"+k] = torch.stack([f[k] for f in seq2])
      
        # Stack the labels into a batch_size x 2 tensor
        batch['labels'] = torch.stack(labels)
        
        return batch    
from collections import defaultdict
from torch.utils.data import Dataset
import random
import torch


class TripletFromPairsDataset(Dataset):
    """
    기존 triplet 구조 대신, 단순히 (wt, var, label) 반환
    CWCL은 batch 내에서 자동으로 모든 pair 비교
    """
    def __init__(self, base_dataset, wt_ids, repeat=1):
        self.base = base_dataset
        self.wt_ids = wt_ids
        self.repeat = repeat
        
        # epoch 길이를 base_dataset 길이와 비슷하게
        self.index_list = list(range(len(base_dataset))) * repeat
    
    def __len__(self):
        return len(self.index_list)
    
    def __getitem__(self, idx):
        real_idx = self.index_list[idx]
        wt, var, y = self.base[real_idx]
        return wt, var, y


class MultiTaskTripletCollator(object):
    """
    CWCL용 collator: (wt, var, label) 배치 생성
    """
    def __call__(self, data):
        wt_list  = [tp[0] for tp in data]
        var_list = [tp[1] for tp in data]
        y_list   = [tp[2] for tp in data]
        
        batch = {}
        
        def stack_block(prefix, lst):
            for k, v in lst[0].items():
                if isinstance(v, torch.Tensor):
                    batch[f"{prefix}{k}"] = torch.stack([f[k] for f in lst])
        
        stack_block("wt_", wt_list)
        stack_block("var_", var_list)
        
        # label shape: (B, num_tasks)
        batch["labels"] = torch.stack([y.view(-1) for y in y_list])
        
        return batch
        
############### FOR TRIPLET LOSS ################
# from collections import defaultdict
# from torch.utils.data import Dataset
# import random
# class TripletFromPairsDataset(Dataset):
#     def __init__(self, base_dataset, wt_ids, repeat=1):
#         self.base = base_dataset
#         self.wt_ids = wt_ids
#         self.repeat = repeat
        
#         self.groups = defaultdict(list)
#         for idx, wt in enumerate(wt_ids):
#             self.groups[wt].append(idx)

#         # epoch 길이를 base_dataset 길이와 비슷하게
#         self.index_list = list(range(len(base_dataset))) * repeat

#     def __len__(self):
#         return len(self.index_list)

#     def __getitem__(self, idx):
#         # anchor row 하나 선택
#         anchor_idx = self.index_list[idx]
#         wt_id = self.wt_ids[anchor_idx]

#         # 같은 wt 그룹에서 partner 하나 랜덤
#         candidates = self.groups[wt_id]
#         if len(candidates) < 2:
#             # fallback: anchor만 리턴하거나 스킵
#             partner_idx = anchor_idx
#         else:
#             # anchor와 다른 index 중 하나
#             partner_idx = random.choice([i for i in candidates if i != anchor_idx])

#         wt1, var1, y1 = self.base[anchor_idx]
#         wt2, var2, y2 = self.base[partner_idx]

#         wt_item = wt1

#         d1 = torch.norm(y1, p=2)
#         d2 = torch.norm(y2, p=2)

#         if d1 <= d2:
#             pos_item, neg_item = var1, var2
#             y_pos, y_neg = y1, y2
#         else:
#             pos_item, neg_item = var2, var1
#             y_pos, y_neg = y2, y1

#         return wt_item, pos_item, neg_item, y_pos, y_neg


# class MultiTaskTripletCollator(object):
#     def __call__(self, data):
#         wt_list   = [tp[0] for tp in data]
#         var1_list = [tp[1] for tp in data]
#         var2_list = [tp[2] for tp in data]
#         y1_list   = [tp[3] for tp in data]
#         y2_list   = [tp[4] for tp in data]

#         batch = {}

#         def stack_block(prefix, lst):
#             for k, v in lst[0].items():
#                 if isinstance(v, torch.Tensor):
#                     batch[f"{prefix}{k}"] = torch.stack([f[k] for f in lst])

#         stack_block("wt_", wt_list)
#         stack_block("var1_", var1_list)
#         stack_block("var2_", var2_list)

#         # 🔥 label shape 강제 통일: (B,3)
#         batch["labels_var1"] = torch.stack([y.view(-1) for y in y1_list])  
#         batch["labels_var2"] = torch.stack([y.view(-1) for y in y2_list])

#         return batch
############### FOR TRIPLET LOSS ################


# class MultiTaskVarDataset(torch.utils.data.Dataset):
#     def __init__(self, encodings1, encodings2, labels_task1, labels_task2):
#         """
#         Dataset for multi-task learning with two tasks
        
#         Args:
#             encodings1: Dictionary of encodings for sequence 1
#             encodings2: Dictionary of encodings for sequence 2
#             labels_task1: List of labels for task 1
#             labels_task2: List of labels for task 2
#         """
#         self.encodings1 = encodings1
#         self.encodings2 = encodings2
#         self.labels_task1 = labels_task1
#         self.labels_task2 = labels_task2
        
#         # Sanity check to ensure all data has the same length
#         assert len(labels_task1) == len(labels_task2), "Labels for both tasks must have the same length"
        
#     def __getitem__(self, idx):
#         item1 = {key: torch.tensor(val[idx]) for key, val in self.encodings1.items()}
#         item2 = {key: torch.tensor(val[idx]) for key, val in self.encodings2.items()}
        
#         # Create a 2D label tensor with both task labels
#         label = torch.tensor([self.labels_task1[idx], self.labels_task2[idx]], dtype=torch.float)
        
#         return (item1, item2, label)
    
#     def __len__(self):
#         return len(self.labels_task1)
    
# class MultiTaskVarCollator(object):
#     def __init__(self):
#         """
#         Collator for multi-task data
#         """
#         pass
        
#     def __call__(self, data):
#         seq1 = [tp[0] for tp in data]
#         seq2 = [tp[1] for tp in data]
#         labels = [tp[2] for tp in data]  # Each label is now a tensor of shape [2]
        
#         batch = {}
#         for k, v in seq1[0].items():
#             if k not in ("label", "label_ids") and v is not None and not isinstance(v, str):
#                 if isinstance(v, torch.Tensor):
#                     batch["seq1_"+k] = torch.stack([f[k] for f in seq1])
               
                
#         for k, v in seq2[0].items():
#             if k not in ("label", "label_ids") and v is not None and not isinstance(v, str):
#                 if isinstance(v, torch.Tensor):
#                     batch["seq2_"+k] = torch.stack([f[k] for f in seq2])
      
#         # Stack the labels into a batch_size x 2 tensor
#         batch['labels'] = torch.stack(labels)
        
#         return batch    

        
class MultiTaskVarOnlyCollator(object):
    def __init__(self):
        """
        Collator for multi-task data
        """
        pass
        
    def __call__(self, data):
        seq = [tp[0] for tp in data]
        labels = [tp[1] for tp in data]  # Each label is now a tensor of shape [2]
        
        batch = {}
        for k, v in seq[0].items():
            if k not in ("label", "label_ids") and v is not None and not isinstance(v, str):
                if isinstance(v, torch.Tensor):
                    batch["seq_"+k] = torch.stack([f[k] for f in seq])
               
      
        # Stack the labels into a batch_size x 2 tensor
        batch['labels'] = torch.stack(labels)
        
        return batch


class MultiTaskVarOnlyDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels_task1, labels_task2, labels_task3, labels_task4):
        """
        Dataset for multi-task learning with two tasks
        
        Args:
            encodings1: Dictionary of encodings for sequence 1
            encodings2: Dictionary of encodings for sequence 2
            labels_task1: List of labels for task 1
            labels_task2: List of labels for task 2
        """
        self.encodings = encodings
        self.labels_task1 = labels_task1
        self.labels_task2 = labels_task2
        self.labels_task3 = labels_task3
        self.labels_task4 = labels_task4
        
        # Sanity check to ensure all data has the same length
        assert len(labels_task1) == len(labels_task2), "Labels for both tasks must have the same length"
        
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}

        
        # Create a 2D label tensor with both task labels
        label = torch.tensor([self.labels_task1[idx], self.labels_task2[idx], self.labels_task3[idx], self.labels_task4[idx]], dtype=torch.float)
        
        return (item, label)
    
    def __len__(self):
        return len(self.labels_task1)
    
class PairToFakeTripletDataset(Dataset):
    """
    base_dataset: MultiTaskVarDataset (wt, variant, y[3])

    반환: (wt_item, var1_item, var2_item, y1, y2)
    여기서 var2 = var1, y2 = y1 (가짜 triplet)
    """
    def __init__(self, base_dataset):
        self.base = base_dataset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        wt_item, var_item, y = self.base[idx]
        # var2 / y2 를 그냥 복제
        return wt_item, var_item, var_item, y, y    


from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.metrics import r2_score, mean_squared_error
    
# source: https://jesusleal.io/2021/04/21/Longformer-multilabel-classification/
def multi_label_metrics(predictions, labels, threshold=0.5):
    # first, apply sigmoid on predictions which are of shape (batch_size, num_labels)
    sigmoid = torch.nn.Sigmoid()
    probs = sigmoid(torch.Tensor(predictions))
    # next, use threshold to turn them into integer predictions
    y_pred = np.zeros(probs.shape)
    y_pred[np.where(probs >= threshold)] = 1
    # finally, compute metrics
    y_true = labels
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_pred)
    accuracy = accuracy_score(y_true, y_pred)
    # return as dictionary
    metrics = {'f1': f1,
               'roc_auc': roc_auc,
               'accuracy': accuracy}
    return metrics


def eval_reg_metrics_nosig(predictions, labels):
    # first, apply sigmoid on predictions which are of shape (batch_size, num_labels)
    #sigmoid = torch.nn.Sigmoid()
    y_pred = predictions.flatten()
    # next, use threshold to turn them into integer predictions
    # finally, compute metrics
    y_true = labels.flatten()
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    rsq = r2_score(y_true, y_pred)
    # return as dictionary
    metrics = {'rmse': rmse,
               'r2': rsq}
    return metrics

import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def eval_multitask_reg_metrics(predictions, labels):
    """
    Compute regression metrics for multiple tasks
    
    Args:
        predictions: tensor of shape (batch_size, num_tasks)
        labels: tensor of shape (batch_size, num_tasks)
        
    Returns:
        Dictionary with metrics for each task and averages
    """
    from sklearn.metrics import mean_squared_error, r2_score
    import numpy as np
    
    # Convert tensors to numpy if they aren't already
    if hasattr(predictions, 'cpu'):
        predictions = predictions.cpu().detach().numpy()
    if hasattr(labels, 'cpu'):
        labels = labels.cpu().detach().numpy()
    
    num_tasks = predictions.shape[1]
    metrics = {}
    
    # Calculate metrics for each task
    for task_idx in range(num_tasks):
        y_pred = predictions[:, task_idx]
        # if task_idx == 0:
        #y_pred = sigmoid(y_pred)
        y_true = labels[:, task_idx]
        
        rmse = mean_squared_error(y_true, y_pred, squared=False)
        r2 = r2_score(y_true, y_pred)
        
        metrics[f'rmse_task{task_idx+1}'] = rmse
        metrics[f'r2_task{task_idx+1}'] = r2
    
    # Calculate average R² score across all tasks
    metrics['r2_avg'] = np.mean([metrics[f'r2_task{task_idx+1}'] for task_idx in range(num_tasks)])
    
    return metrics