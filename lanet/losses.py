import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_balanced_weights(class_counts, beta: float = 0.9999):
    counts = np.asarray(class_counts, dtype=np.float64)
    eff = (1.0 - beta) / (1.0 - beta ** counts)
    w = eff / eff.sum() * len(counts)
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=-1)
        p = logp.exp()
        logpt = logp.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = p.gather(1, target.unsqueeze(1)).squeeze(1).clamp_min(1e-8)
        loss = -(1.0 - pt).pow(self.gamma) * logpt
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


def build_loss(loss_name: str, class_counts, cfg: dict, device="cuda"):
    loss_name = (loss_name or "ce").lower()
    counts = torch.tensor(class_counts, dtype=torch.float32, device=device)

    if loss_name == "ce":
        return nn.CrossEntropyLoss(), None

    if loss_name == "focal":
        gamma = float(cfg.get("focal_gamma", 2.0))
        return FocalLoss(gamma=gamma).to(device), None

    if loss_name == "cb":
        beta = float(cfg.get("cb_beta", 0.9999))
        w = class_balanced_weights(class_counts, beta).to(device)
        return nn.CrossEntropyLoss(weight=w), None

    if loss_name == "focal_cb":
        gamma = float(cfg.get("focal_gamma", 2.0))
        beta = float(cfg.get("cb_beta", 0.9999))
        w = class_balanced_weights(class_counts, beta)
        return FocalLoss(gamma=gamma, weight=w).to(device), None

    if loss_name == "la":
        tau = float(cfg.get("la_tau", 1.0))
        prior = counts / counts.sum()
        log_prior = torch.log(prior.clamp_min(1e-8))

        def adjust(logits):
            return logits + tau * log_prior

        return nn.CrossEntropyLoss(), adjust

    raise ValueError(f"unknown loss: {loss_name}")
