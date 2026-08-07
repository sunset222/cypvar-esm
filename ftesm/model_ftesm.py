"""
CYPVarAM (LoRA last-5 layers + Linear proj):
- LoRA on layers 25-29 (i > 24), r=16 by default
- proj_ffn: Linear (960 -> 300) + LayerNorm
- hidden_size=300: matches MoleBERT substrate feature dimension
"""

import torch
from torch import nn
import torch.nn.functional as F
from transformers.modeling_outputs import SequenceClassifierOutput
from typing import Optional, List, Dict
import torch.distributed as dist


def gather_with_grad(tensor):
    if not dist.is_initialized():
        return tensor
    world_size = dist.get_world_size()
    tensors_gather = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(tensors_gather, tensor)
    tensors_gather[dist.get_rank()] = tensor
    return torch.cat(tensors_gather, dim=0)


class LinearProj(nn.Module):
    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)
        self.norm   = nn.LayerNorm(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.linear(x))


class Featurizer(nn.Module):
    def __init__(self, esm_model, input_size: int = 960, proj_size: int = 300, no_proj: bool = False):
        super().__init__()
        self.esm = esm_model
        self.no_proj = no_proj
        if no_proj:
            assert input_size == proj_size, f"no_proj requires input_size==proj_size, got {input_size} vs {proj_size}"
            self.proj_ffn = nn.Identity()
        else:
            self.proj_ffn = LinearProj(input_size, proj_size)

    def forward(self, seq1_input_ids, seq1_attention_mask, seq2_input_ids, seq2_attention_mask):
        out1 = self.esm(seq1_input_ids, attention_mask=seq1_attention_mask,
                        output_attentions=False, output_hidden_states=False)
        out2 = self.esm(seq2_input_ids, attention_mask=seq2_attention_mask,
                        output_attentions=False, output_hidden_states=False)
        return self.proj_ffn(out1.last_hidden_state), self.proj_ffn(out2.last_hidden_state)


class ClassificationHead(nn.Module):
    def __init__(self, hidden_size, num_tasks=3, num_classes=3, dropout=0.1):
        super().__init__()
        self.num_tasks = num_tasks
        self.shared = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.SiLU(), nn.Dropout(dropout)
        )
        self.task_heads = nn.ModuleList([nn.Linear(hidden_size, num_classes) for _ in range(num_tasks)])

    def forward(self, x):
        s = self.shared(x)
        return [h(s) for h in self.task_heads]




class RegressionHead(nn.Module):
    """Directly predict normalized continuous label values."""
    def __init__(self, hidden_size, num_tasks=3, dropout=0.1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, num_tasks),
        )

    def forward(self, x):
        return self.head(x)  # (batch, num_tasks)

class WTConditionedTransform(nn.Module):
    """FiLM conditioning: WT embedding defines the projection space.
    If use_film=False, reduces to a simple LayerNorm (no wt conditioning)."""
    def __init__(self, hidden_size, proj_size=128, use_film=True):
        super().__init__()
        self.use_film = use_film
        if use_film:
            self.wt_to_gamma = nn.Linear(proj_size, proj_size)
            self.wt_to_beta  = nn.Linear(proj_size, proj_size)
        self.norm = nn.LayerNorm(proj_size)

    def forward(self, x, wt_pooled):
        if not self.use_film:
            return self.norm(x)
        gamma = self.wt_to_gamma(wt_pooled)
        beta  = self.wt_to_beta(wt_pooled)
        return gamma * self.norm(x) + beta


class CYPVarAM(nn.Module):
    def __init__(
        self, esm_model, num_tasks=3, num_classes=3, input_size=960, hidden_size=300,
        proj_size=128, temperature=0.07, lambda_cls=1.0, lambda_cwcl=1.0, cwcl_v2l_weight=0.5,
        label_means=None, label_stds=None, thresholds=None, dropout=0.1, use_regression=False, use_film=True, cwcl_use_diff=False, cwcl_raw_label_sim=False, plain_contrastive=False,
        no_proj=False,
    ):
        super().__init__()
        if no_proj:
            hidden_size = input_size
        self.no_proj = no_proj
        self.hidden_size = hidden_size
        self.num_tasks   = num_tasks
        self.num_classes = num_classes
        self.temperature = temperature
        self.lambda_cls  = lambda_cls
        self.lambda_cwcl = lambda_cwcl
        self.cwcl_v2l_weight = cwcl_v2l_weight

        self.use_regression = use_regression
        self.cwcl_use_diff = cwcl_use_diff
        self.cwcl_raw_label_sim = cwcl_raw_label_sim
        self.plain_contrastive = plain_contrastive
        self.featurizer          = Featurizer(esm_model, input_size=input_size, proj_size=hidden_size, no_proj=no_proj)
        if use_regression:
            self.regression_head = RegressionHead(hidden_size, num_tasks, dropout)
        else:
            self.classification_head = ClassificationHead(hidden_size, num_tasks, num_classes, dropout)
        self.label_projector     = nn.Sequential(
            nn.Linear(num_tasks, hidden_size), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )
        self.wt_transform = WTConditionedTransform(hidden_size=hidden_size, proj_size=hidden_size, use_film=use_film)

        self.register_buffer("label_stds",  torch.tensor(label_stds,  dtype=torch.float32))
        self.register_buffer("label_means", torch.tensor(label_means, dtype=torch.float32))

        if thresholds is None:
            thresholds = [[0.34, 0.564], [0.0, 4.0], [0.0, 1.5]]
        self.thresholds = [torch.tensor(t, dtype=torch.float32) for t in thresholds]
        print(f"[CYPVarAM-Linear] hidden={hidden_size}, num_tasks={num_tasks}, no_proj={no_proj}, label_stds={self.label_stds}")

    def continuous_to_class(self, labels):
        device = labels.device
        out = torch.zeros(labels.size(0), self.num_tasks, dtype=torch.long, device=device)
        for t in range(self.num_tasks):
            cls = torch.zeros(labels.size(0), dtype=torch.long, device=device)
            for thr in self.thresholds[t].to(device):
                cls = cls + (labels[:, t] >= thr).long()
            out[:, t] = cls
        return out

    def mean_pooling(self, hidden, mask):
        m = mask.unsqueeze(-1).float()
        return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)

    def compute_classification_loss(self, logits_list, labels):
        total = sum(F.cross_entropy(logits_list[t], labels[:, t].long()) for t in range(self.num_tasks))
        return total / self.num_tasks

    def compute_regression_loss(self, pred, labels):
        """MSE on z-score normalized labels."""
        ln = (labels - self.label_means) / (self.label_stds + 1e-8)
        return F.mse_loss(pred, ln)

    def compute_cwcl_loss(self, var_pooled, label_proj, wt_pooled, diff=None, raw_norm_labels=None):
        B, device = var_pooled.size(0), var_pooled.device
        if B < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # Variant representation: use diff_emb if configured, else var_pooled
        var_input = diff if (self.cwcl_use_diff and diff is not None) else var_pooled
        var_t   = F.normalize(self.wt_transform(var_input, wt_pooled), dim=-1)
        label_t = F.normalize(self.wt_transform(label_proj, wt_pooled), dim=-1)

        all_var   = gather_with_grad(var_t)
        all_label = gather_with_grad(label_t)

        rank_ = dist.get_rank() if dist.is_initialized() else 0
        start_ = rank_ * B

        # Plain InfoNCE: each (var_i, label_i) is the only positive for sample i
        if self.plain_contrastive:
            targets = torch.arange(start_, start_ + B, device=device)
            logits_v2l = torch.mm(var_t, all_label.t()) / self.temperature
            loss_v2l = F.cross_entropy(logits_v2l, targets)
            logits_l2v = torch.mm(label_t, all_var.t()) / self.temperature
            loss_l2v = F.cross_entropy(logits_l2v, targets)
            a = self.cwcl_v2l_weight
            return a * loss_v2l + (1 - a) * loss_l2v

        # Raw label sim weights (use raw normalized labels instead of projected)
        if self.cwcl_raw_label_sim and raw_norm_labels is not None:
            raw_t = F.normalize(raw_norm_labels, dim=-1)
            all_raw = gather_with_grad(raw_t)
        else:
            all_raw = all_label  # fallback: use projected labels

        rank  = dist.get_rank() if dist.is_initialized() else 0
        start = rank * B

        W = (torch.mm(all_raw, all_raw.t()) + 1) / 2

        logits_v2l = torch.mm(var_t, all_label.t()) / self.temperature
        w = W[start:start+B]
        w = w / w.sum(1, keepdim=True).clamp(min=1e-9)
        loss_v2l = -(w * F.log_softmax(logits_v2l, dim=-1)).sum(1).mean()

        logits_l2v = torch.mm(label_t, all_var.t()) / self.temperature
        wr = W[:, start:start+B].t()
        wr = wr / wr.sum(1, keepdim=True).clamp(min=1e-9)
        loss_l2v = -(wr * F.log_softmax(logits_l2v, dim=-1)).sum(1).mean()

        a = self.cwcl_v2l_weight
        return a * loss_v2l + (1.0 - a) * loss_l2v

    def forward(self, wt_input_ids, wt_attention_mask, var_input_ids, var_attention_mask,
                labels=None, return_embeddings=False):
        wt_h, var_h = self.featurizer(wt_input_ids, wt_attention_mask, var_input_ids, var_attention_mask)
        wt_p  = self.mean_pooling(wt_h,  wt_attention_mask)
        var_p = self.mean_pooling(var_h, var_attention_mask)
        diff  = var_p - wt_p

        if self.use_regression:
            pred   = self.regression_head(diff)   # (batch, num_tasks)
            logits = pred.unsqueeze(-1)            # (batch, num_tasks, 1) for compat
            loss = None
            if labels is not None:
                labels    = labels.to(wt_input_ids.device).float()
                loss_reg  = self.compute_regression_loss(pred, labels)
                ln        = (labels - self.label_means) / (self.label_stds + 1e-8)
                loss_cwcl = self.compute_cwcl_loss(var_p, self.label_projector(ln), wt_p, diff=diff, raw_norm_labels=ln)
                loss = self.lambda_cls * loss_reg + self.lambda_cwcl * loss_cwcl
        else:
            logits_list = self.classification_head(diff)
            logits      = torch.stack(logits_list, dim=1)
            loss = None
            if labels is not None:
                labels    = labels.to(wt_input_ids.device).float()
                loss_cls  = self.compute_classification_loss(logits_list, self.continuous_to_class(labels))
                ln        = (labels - self.label_means) / (self.label_stds + 1e-8)
                loss_cwcl = self.compute_cwcl_loss(var_p, self.label_projector(ln), wt_p, diff=diff, raw_norm_labels=ln)
                loss = self.lambda_cls * loss_cls + self.lambda_cwcl * loss_cwcl

        hs = (var_p, wt_p, diff) if return_embeddings else None
        return SequenceClassifierOutput(loss=loss, logits=logits, hidden_states=hs)

    def get_embeddings(self, wt_input_ids, wt_attention_mask, var_input_ids, var_attention_mask):
        self.eval()
        with torch.no_grad():
            out = self.forward(wt_input_ids, wt_attention_mask, var_input_ids, var_attention_mask,
                               return_embeddings=True)
        v, w, d = out.hidden_states
        return {'var_pooled': v, 'wt_pooled': w, 'diff_emb': d}

    def extract_var_embedding(self, var_input_ids, var_attention_mask):
        self.eval()
        with torch.no_grad():
            h = self.featurizer.esm(var_input_ids, attention_mask=var_attention_mask,
                                    output_attentions=False, output_hidden_states=False).last_hidden_state
            return self.mean_pooling(self.featurizer.proj_ffn(h), var_attention_mask)
