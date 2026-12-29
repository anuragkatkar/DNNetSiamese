"""
Loss functions for DNNet.

1. ContrastiveLoss  – eq. (7) in the paper
   L_con(i, x1, x2) = (1-i)[max(0, m-d)]² + i·d²
   where i=1 for positive pairs, i=0 for negatives, d = Euclidean distance.

2. ArcFaceLoss      – eq. (8) in the paper  (Deng et al., CVPR 2019)
   L_arc = -1/N Σ log [ e^{s·cos(θ_yi + m)} /
                        (e^{s·cos(θ_yi + m)} + Σ_{j≠yi} e^{s·cos θ_j}) ]

3. TotalLoss        – eq. (9)
   L_total = L_con + ½(L_arc(anchor) + L_arc(pair))

4. UniformityLoss   – Wang & Isola (2020), different-identity pairs only
   L_u = log mean_{y_i≠y_j} exp(-t·||z_i - z_j||²)

5. CovarianceLoss   – trace-normalised distance from an isotropic covariance
   L_cov = ||C / tr(C) - I/D||_F²
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss (eq. 7).

    Args:
        margin: m in the paper (default 2.0)
    """

    def __init__(self, margin: float = 2.0):
        super().__init__()
        self.margin = margin

    def forward(
        self,
        emb1: torch.Tensor,   # anchor embeddings    (B, D)
        emb2: torch.Tensor,   # pair   embeddings    (B, D)
        labels: torch.Tensor, # binary labels        (B,)  1=positive 0=negative
    ) -> torch.Tensor:
        # Euclidean distance (paper uses l2 distance, not squared)
        d = F.pairwise_distance(emb1, emb2, p=2)   # (B,)

        labels = labels.float()

        # Positive pair loss: i·d²
        pos_loss = labels * d.pow(2)

        # Negative pair loss: (1-i)·[max(0, m-d)]²
        neg_loss = (1 - labels) * F.relu(self.margin - d).pow(2)

        loss = torch.mean(pos_loss + neg_loss)
        return loss


class ArcFaceLinear(nn.Module):
    """
    ArcFace projection layer (eq. 8).

    Maintains a learnable weight matrix W ∈ R^{num_classes × embedding_dim}.
    The forward pass returns the raw cosine logits *before* applying the
    angular margin – the margin is added inside ArcFaceLoss.forward.

    This is kept as a separate nn.Module so its parameters can be optimised
    with a different optimiser (SGD) as specified in the paper.
    """

    def __init__(self, embedding_dim: int, num_classes: int):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Return normalised cosine logits (B, num_classes)."""
        # L2-normalise both embeddings and weight rows
        norm_emb = F.normalize(embeddings, p=2, dim=1)
        norm_w   = F.normalize(self.weight, p=2, dim=1)
        cosine   = F.linear(norm_emb, norm_w)          # (B, num_classes)
        return cosine


class ArcFaceLoss(nn.Module):
    """
    ArcFace loss (eq. 8).

    Args:
        scale  : s in the paper (default 30.0)
        margin : m in the paper, angular margin penalty (default 0.5 rad)
    """

    def __init__(self, scale: float = 30.0, margin: float = 0.5):
        super().__init__()
        self.scale  = scale
        self.margin = margin
        self.ce     = nn.CrossEntropyLoss()

    def forward(
        self,
        cosine_logits: torch.Tensor,  # (B, num_classes) from ArcFaceLinear
        labels: torch.Tensor,          # (B,) class indices (long)
    ) -> torch.Tensor:
        # ── Add angular margin to the target class angle ──────────────────
        # cos(θ_yi + m) = cos θ_yi · cos m  − sin θ_yi · sin m
        cos_theta = cosine_logits.float().clamp(-1 + 1e-4, 1 - 1e-4)
        theta        = torch.acos(cos_theta)
        cos_m        = math.cos(self.margin)
        sin_m        = math.sin(self.margin)
        sin_theta    = torch.sqrt(1.0 - cos_theta.pow(2))

        # Modified cosine for target class
        cos_theta_m  = cos_theta * cos_m - sin_theta * sin_m

        # Only apply margin to the ground-truth class
        one_hot = torch.zeros_like(cosine_logits)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
        output = one_hot * cos_theta_m + (1.0 - one_hot) * cos_theta

        # Scale and cross-entropy
        output = output * self.scale
        loss   = self.ce(output, labels)
        return loss

class CosineDistanceLoss(nn.Module):
    """
    Cosine Distance Loss
    """

    def __init__(self, margin: float = 1.5):
        super().__init__()
        self.margin = margin

    def forward(
            self,
            anchor_embedding: torch.Tensor,
            pair_embedding: torch.Tensor,
            label: torch.Tensor

    ) -> torch.Tensor:
        anchor_norm = torch.Tensor.norm(anchor_embedding, p=2, dim=1)
        pair_norm = torch.Tensor.norm(pair_embedding, p=2, dim=1)

        dotproduct = torch.Tensor.sum(anchor_embedding * pair_embedding, dim=1)

        cosine_similarity =  dotproduct/anchor_norm/pair_norm
        cosine_distance = 1 - cosine_similarity

        pos_loss = label * cosine_distance
        neg_loss = (1 - label) * (F.relu(self.margin - cosine_distance))

        loss = torch.Tensor.mean(pos_loss + neg_loss)

        return loss



class UniformityLoss(nn.Module):
    """
    Uniformity loss over pairs of DIFFERENT identities, so that images of the
    same dog are never pushed apart.

    Args:
        t: temperature of the Gaussian kernel (default 2.0)
    """

    def __init__(self, t: float = 2.0):
        super().__init__()
        self.t = t

    def forward(
        self,
        embeddings: torch.Tensor,  # (N, D)
        classes: torch.Tensor,     # (N,) identity index
    ) -> torch.Tensor:
        z = F.normalize(embeddings.float(), p=2, dim=1)
        # For unit vectors ||a - b||² = 2 - 2·cos
        sq_dist = (2.0 - 2.0 * (z @ z.T)).clamp(min=0.0)

        # Also removes the diagonal (each sample shares its own identity)
        different = classes.unsqueeze(0) != classes.unsqueeze(1)
        if not different.any():
            return z.sum() * 0.0

        kernel = -self.t * sq_dist[different]
        # log(mean(exp(x))), computed stably
        return torch.logsumexp(kernel, dim=0) - math.log(kernel.numel())


class CovarianceLoss(nn.Module):
    """
    Penalises unequal variance across dimensions and correlation between them.

    The covariance is divided by its trace, so only the relative spread of
    variance matters. The value equals 1/PR - 1/D for the batch.
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:  # (N, D)
        z = F.normalize(embeddings.float(), p=2, dim=1)
        z = z - z.mean(dim=0, keepdim=True)

        cov = z.T @ z / max(z.size(0) - 1, 1)
        cov = cov / torch.trace(cov).clamp(min=self.eps)

        identity = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
        return (cov - identity / z.size(1)).pow(2).sum()


class TotalLoss(nn.Module):
    """
    Combined loss:
        L_total = L_con + L_cosine + L_arc(anchor) + L_arc(pair)
                  + lambda_uniform · L_u + lambda_cov · L_cov

    Each of the first three terms can be switched off with its use_* flag.
    The two regularisers are off by default (weight 0). Their unweighted
    values are kept in self.last_uniform and self.last_cov for logging.
    """

    def __init__(
        self,
        contrastive_margin: float = 2.0,
        cosine_margin:      float = 1.5,
        arcface_scale:      float = 30.0,
        arcface_margin:     float = 0.5,
        use_con:            bool  = True,
        use_cosine:         bool  = True,
        use_arcface:        bool  = True,
        lambda_uniform:     float = 0.0,
        lambda_cov:         float = 0.0,
        uniformity_t:       float = 2.0,
    ):
        super().__init__()
        self.contrastive    = ContrastiveLoss(margin=contrastive_margin)
        self.cosine         = CosineDistanceLoss(margin=cosine_margin)
        self.arcface        = ArcFaceLoss(scale=arcface_scale, margin=arcface_margin)
        self.use_con        = use_con
        self.use_cosine     = use_cosine
        self.use_arcface    = use_arcface
        self.uniformity     = UniformityLoss(t=uniformity_t)
        self.covariance     = CovarianceLoss()
        self.lambda_uniform = lambda_uniform
        self.lambda_cov     = lambda_cov
        self.last_uniform   = None
        self.last_cov       = None

    def forward(
        self,
        anchor_emb:    torch.Tensor,   # (B, D)
        pair_emb:      torch.Tensor,   # (B, D)
        pair_labels:   torch.Tensor,   # (B,)  binary: 1=same, 0=diff
        anchor_logits: torch.Tensor,   # (B, num_classes) cosine logits for anchor
        pair_logits:   torch.Tensor,   # (B, num_classes) cosine logits for pair
        anchor_class:  torch.Tensor,   # (B,) true class index for anchor
        pair_class:    torch.Tensor,   # (B,) true class index for pair
    ) -> tuple:
        l_con = self.contrastive(anchor_emb, pair_emb, pair_labels)
        l_cosine = self.cosine(anchor_emb, pair_emb, pair_labels)
        l_arc_anchor = self.arcface(anchor_logits, anchor_class)
        l_arc_pair   = self.arcface(pair_logits,   pair_class)
        l_total      = self.use_con*l_con + self.use_cosine*l_cosine + self.use_arcface*(l_arc_anchor + l_arc_pair)

        # Regularisers see anchors and pairs together for a larger sample
        all_emb     = torch.cat([anchor_emb, pair_emb], dim=0)
        all_classes = torch.cat([anchor_class, pair_class], dim=0)
        l_uniform   = self.uniformity(all_emb, all_classes)
        l_cov       = self.covariance(all_emb)
        l_total     = l_total + self.lambda_uniform * l_uniform + self.lambda_cov * l_cov

        self.last_uniform = l_uniform.detach()
        self.last_cov     = l_cov.detach()
        return l_total, l_con, l_cosine, l_arc_anchor, l_arc_pair