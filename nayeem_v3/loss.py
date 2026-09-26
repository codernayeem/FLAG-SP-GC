import torch
import torch.nn as nn
import torch.nn.functional as F


class OrthogonalProjectionLoss(nn.Module):
    """
    Orthogonal Projection Loss (OPL)
    Enforces representations of different classes/identities to be orthogonal to each other,
    while pulling representations of the same class together.
    """
    def __init__(self, eps=1e-6, neg_weight=0.7):
        super(OrthogonalProjectionLoss, self).__init__()
        self.eps = eps
        self.neg_weight = neg_weight

    def forward(self, features, labels):
        """
        features: [B, D]
        labels: [B]
        """
        device = features.device
        features = F.normalize(features, p=2, dim=1)

        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.t()).bool().to(device)
        eye = torch.eye(mask.shape[0], mask.shape[1], device=device).bool()

        mask_pos = mask.masked_fill(eye, 0).float()
        mask_neg = (~mask).float()

        dot_prod = torch.matmul(features, features.t())

        pos_count = mask_pos.sum()
        neg_count = mask_neg.sum()

        if pos_count > 0:
            pos_pairs_mean = (mask_pos * dot_prod).sum() / (pos_count + self.eps)
        else:
            pos_pairs_mean = torch.tensor(1.0, device=device)

        if neg_count > 0:
            neg_pairs_mean = torch.abs(mask_neg * dot_prod).sum() / (neg_count + self.eps)
        else:
            neg_pairs_mean = torch.tensor(0.0, device=device)

        loss = (1.0 - pos_pairs_mean) + (self.neg_weight * neg_pairs_mean)
        return loss, pos_pairs_mean, neg_pairs_mean


class FOPLoss(nn.Module):
    """
    Combined Loss for FOP:
    Loss = CrossEntropy(logits, labels) + alpha * OPL(fused_features, labels)
    """
    def __init__(self, alpha=2.0, neg_weight=0.7):
        super(FOPLoss, self).__init__()
        self.alpha = alpha
        self.ce = nn.CrossEntropyLoss()
        self.opl = OrthogonalProjectionLoss(neg_weight=neg_weight)

    def forward(self, fused_feats, logits, labels):
        ce_loss = self.ce(logits, labels)
        opl_loss, pos_sim, neg_sim = self.opl(fused_feats, labels)
        total_loss = ce_loss + self.alpha * opl_loss
        return total_loss, ce_loss, opl_loss, pos_sim, neg_sim
