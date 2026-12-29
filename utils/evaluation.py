"""
Evaluation utilities for DNNet.

Provides:
  - extract_embeddings   : runs the model over a DataLoader → embeddings + labels
  - compute_rank_k       : Rank-K identification accuracy
  - compute_vr_at_far    : Verification Rate at specified False Acceptance Rate
  - compute_roc          : ROC curve (FAR, TAR arrays)
  - compute_confusion    : build confusion matrix for Rank-1 predictions
  - run_tsne             : 2-D t-SNE projection of embeddings
  - compute_participation_ratio : effective number of variance dimensions
  - compute_effective_rank      : entropy-based number of variance dimensions
  - compute_uniformity          : Wang & Isola (2020) uniformity
  - compute_distribution_metrics: the three above, per image and per identity
  - evaluate             : master function that returns a metrics dict
"""

import numpy as np
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sklearn.metrics import roc_curve, auc
from sklearn.metrics import silhouette_score


# ── Embedding extraction ──────────────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(
    model,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Runs the model's get_embedding() over all batches in *loader*.

    Returns:
        embeddings : (N, D) float32 numpy array
        labels     : (N,)   int64   numpy array
    """
    model.eval()
    all_embs, all_labels = [], []

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        embs = model.get_embedding(imgs)          # (B, D)
        all_embs.append(embs.cpu().numpy())
        all_labels.append(labels.numpy())

    embeddings = np.concatenate(all_embs,   axis=0).astype(np.float32)
    labels     = np.concatenate(all_labels, axis=0).astype(np.int64)
    return embeddings, labels


# ── Distance matrix ───────────────────────────────────────────────────────────

def pairwise_l2_distance(embs: np.ndarray) -> np.ndarray:
    """Compute N×N pairwise Euclidean distance matrix."""
    # ||a-b||² = ||a||² + ||b||² - 2·a·bᵀ
    sq = np.sum(embs ** 2, axis=1, keepdims=True)   # (N,1)
    dist_sq = sq + sq.T - 2.0 * (embs @ embs.T)
    dist_sq = np.clip(dist_sq, 0.0, None)           # numerical safety
    return np.sqrt(dist_sq)                         # (N, N)


# ── Rank-K accuracy ───────────────────────────────────────────────────────────

def compute_rank_k(
    embeddings: np.ndarray,
    labels:     np.ndarray,
    k_list:     List[int] = (1, 5),
) -> Dict[str, float]:
    """
    Gallery = all embeddings.  Each sample is queried against all others.
    The query's own slot is excluded from the ranking (leave-one-out).

    Returns dict: {'rank_1': float, 'rank_5': float, ...}
    """
    N = len(labels)
    dist = pairwise_l2_distance(embeddings)   # (N, N)

    # For each query, exclude itself and rank the rest
    np.fill_diagonal(dist, np.inf)

    results = {}
    for k in k_list:
        top_k_indices = np.argsort(dist, axis=1)[:, :k]  # (N, k)
        top_k_labels  = labels[top_k_indices]             # (N, k)
        correct = np.any(top_k_labels == labels[:, None], axis=1)
        results[f"rank_{k}"] = float(correct.mean()) * 100.0

    return results


# ── Verification metrics (VR@FAR, ROC) ───────────────────────────────────────

def _build_verification_pairs(
    embeddings: np.ndarray,
    labels:     np.ndarray,
    max_pairs:  int = 50_000,
    seed:       int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample genuine (same-class) and impostor (diff-class) pairs.
    Returns distances (M,) and binary ground-truth (M,) [1=genuine, 0=impostor].

    We cap at max_pairs per type to keep evaluation tractable.
    """
    rng = np.random.default_rng(seed)
    N   = len(labels)

    # Build same-class pairs
    genuine_pairs, impostor_pairs = [], []
    for i in range(N):
        same = np.where(labels == labels[i])[0]
        diff = np.where(labels != labels[i])[0]
        same = same[same > i]   # upper triangle only
        if len(same):
            genuine_pairs.extend([(i, j) for j in same])
        # Only a few impostors per probe to keep balance
        if len(diff):
            chosen = rng.choice(diff, size=min(2, len(diff)), replace=False)
            impostor_pairs.extend([(i, j) for j in chosen])

    # Subsample if too large
    if len(genuine_pairs) > max_pairs:
        idx = rng.choice(len(genuine_pairs), max_pairs, replace=False)
        genuine_pairs = [genuine_pairs[i] for i in idx]
    if len(impostor_pairs) > max_pairs:
        idx = rng.choice(len(impostor_pairs), max_pairs, replace=False)
        impostor_pairs = [impostor_pairs[i] for i in idx]

    pairs  = genuine_pairs  + impostor_pairs
    gt     = [1] * len(genuine_pairs) + [0] * len(impostor_pairs)
    pairs  = np.array(pairs,  dtype=np.int64)
    gt     = np.array(gt,     dtype=np.int8)

    dist_mat = pairwise_l2_distance(embeddings)
    distances = dist_mat[pairs[:, 0], pairs[:, 1]]
    return distances, gt


def compute_vr_at_far(
    embeddings:      np.ndarray,
    labels:          np.ndarray,
    far_thresholds:  List[float] = (0.001, 0.0001),
) -> Dict[str, float]:
    """
    Compute Verification Rate (TAR) at specific False Acceptance Rates.

    Returns dict: {'vr_far_0.001': float, 'vr_far_0.0001': float, ...}
    """
    distances, gt = _build_verification_pairs(embeddings, labels)

    # sklearn roc_curve works on similarity (higher = more similar).
    # Distances are inverted: similarity = -distance.
    similarity = -distances
    fpr, tpr, _ = roc_curve(gt, similarity)

    results = {}
    for far in far_thresholds:
        # Find the largest TAR where FPR ≤ FAR
        idx = np.searchsorted(fpr, far, side='right') - 1
        idx = max(0, min(idx, len(tpr) - 1))
        key = f"vr_far_{far}"
        results[key] = float(tpr[idx]) * 100.0

    return results


def compute_roc(
    embeddings: np.ndarray,
    labels:     np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Returns fpr, tpr, auc_score."""
    distances, gt = _build_verification_pairs(embeddings, labels)
    similarity    = -distances
    fpr, tpr, _   = roc_curve(gt, similarity)
    auc_score     = auc(fpr, tpr)
    return fpr, tpr, auc_score


# ── Confusion matrix ──────────────────────────────────────────────────────────

def compute_confusion(
    embeddings: np.ndarray,
    labels:     np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (true_labels, pred_labels) for Rank-1 classification.
    Suitable for plotting with seaborn/matplotlib.
    """
    N    = len(labels)
    dist = pairwise_l2_distance(embeddings)
    np.fill_diagonal(dist, np.inf)
    pred_indices = np.argmin(dist, axis=1)   # nearest neighbour
    pred_labels  = labels[pred_indices]
    return labels, pred_labels


# ── t-SNE ─────────────────────────────────────────────────────────────────────

def run_tsne(
    embeddings: np.ndarray,
    labels:     np.ndarray,
    max_samples: int = 2000,
    seed:        int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    2-D t-SNE projection (paper Figure 9).
    Subsamples to max_samples if the dataset is large.

    Returns tsne_2d (N, 2), labels (N,).
    """
    from sklearn.manifold import TSNE

    if len(embeddings) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(embeddings), max_samples, replace=False)
        embeddings = embeddings[idx]
        labels     = labels[idx]

    perplexity = min(30.0, max(2.0, len(embeddings) - 1))
    tsne = TSNE(n_components=2, random_state=seed, perplexity=perplexity)
    proj = tsne.fit_transform(embeddings)
    return proj, labels

def compute_silhouette_score(
        embeddings: np.ndarray,
        labels:     np.ndarray,
    ) -> Dict[str, float]:

    sil = silhouette_score(embeddings, labels, metric="cosine")
    results = {'Silhouette score': sil}
    return results

def compute_eer(
        embeddings: np.ndarray, 
        labels:     np.ndarray,
    ) -> Dict[str, float]:
    # ── Build all genuine and impostor pair cosine distances ──────────
    # Embeddings are L2-normalised so cosine_similarity = embeddings @ embeddings.T
    sim_matrix  = embeddings @ embeddings.T          # (N, N) cosine similarity
    dist_matrix = 1.0 - sim_matrix                   # cosine distance, range [0, 2]
    np.fill_diagonal(dist_matrix, np.inf)

    genuine_dists  = []
    impostor_dists = []

    N = len(labels)
    for i in range(N):
        for j in range(i + 1, N):
            d = dist_matrix[i, j]
            if labels[i] == labels[j]:
                genuine_dists.append(d)
            else:
                impostor_dists.append(d)

    genuine_dists  = np.array(genuine_dists)
    impostor_dists = np.array(impostor_dists)

    # ── Sweep thresholds ──────────────────────────────────────────────
    all_dists  = np.concatenate([genuine_dists, impostor_dists])
    thresholds = np.linspace(all_dists.min(), all_dists.max(), 500)

    far_values, frr_values = [], []
    for thresh in thresholds:
        FA  = np.sum(impostor_dists < thresh)
        TN  = np.sum(impostor_dists >= thresh)
        FAR = FA / (FA + TN) if (FA + TN) > 0 else 0.0
        FN  = np.sum(genuine_dists >= thresh)
        TP  = np.sum(genuine_dists < thresh)
        FRR = FN / (FN + TP) if (FN + TP) > 0 else 0.0
        far_values.append(FAR)
        frr_values.append(FRR)

    far_values = np.array(far_values)
    frr_values = np.array(frr_values)

    # ── EER ───────────────────────────────────────────────────────────
    eer_idx    = np.argmin(np.abs(far_values - frr_values))
    eer_thresh = thresholds[eer_idx]
    eer_value  = (far_values[eer_idx] + frr_values[eer_idx]) / 2.0

    results = {'EER%': eer_value*100, 'EER Threshold': eer_thresh}
    return results

# ── Embedding distribution metrics ───────────────────────────────────────────

def _to_unit_rows(embeddings) -> np.ndarray:
    """NumPy array or torch tensor (N, D) → float64 array with unit-length rows."""
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.detach().cpu().float().numpy()
    x = np.asarray(embeddings, dtype=np.float64)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def covariance_eigenvalues(embeddings) -> np.ndarray:
    """
    Non-zero covariance eigenvalues, in descending order.

    Uses the singular values of the centred data (λ = σ² / (N-1)), which cannot
    go negative. There are at most min(N-1, D) non-zero values.
    """
    x = _to_unit_rows(embeddings)
    if len(x) < 2:
        return np.zeros(0)
    x = x - x.mean(axis=0, keepdims=True)
    eig = np.linalg.svd(x, compute_uv=False) ** 2 / (len(x) - 1)
    return eig[eig > 1e-12]          # drop numerical zeros


def compute_participation_ratio(embeddings) -> float:
    """PR = (Σλ)² / Σλ². Returns 0 if the embeddings have no variance."""
    eig = covariance_eigenvalues(embeddings)
    if eig.size == 0:
        return 0.0
    return float(eig.sum() ** 2 / np.sum(eig ** 2))


def compute_effective_rank(embeddings) -> float:
    """ER = exp(-Σ p·log p), p = λ/Σλ. Returns 0 if there is no variance."""
    eig = covariance_eigenvalues(embeddings)
    if eig.size == 0:
        return 0.0
    p = eig / eig.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def compute_uniformity(embeddings, t: float = 2.0, chunk_size: int = 1024) -> float:
    """
    log mean_{i≠j} exp(-t·||z_i - z_j||²). Lower means more uniform.

    Processes chunk_size rows at a time, so memory is O(chunk_size · N).
    """
    z = _to_unit_rows(embeddings)
    n = len(z)
    if n < 2:
        return float("nan")

    total = 0.0
    for start in range(0, n, chunk_size):
        chunk = z[start:start + chunk_size]
        # For unit vectors ||a - b||² = 2 - 2·cos
        sq_dist = np.clip(2.0 - 2.0 * (chunk @ z.T), 0.0, None)
        kernel = np.exp(-t * sq_dist)
        rows = np.arange(len(chunk))
        kernel[rows, start + rows] = 0.0          # exclude i == j
        total += kernel.sum()

    return float(np.log(total / (n * (n - 1))))


def compute_identity_centroids(embeddings, labels) -> np.ndarray:
    """One L2-normalised mean embedding per identity, shape (num_ids, D)."""
    z = _to_unit_rows(embeddings)
    labels = np.asarray(labels)
    centroids = np.stack([z[labels == c].mean(axis=0) for c in np.unique(labels)])
    return _to_unit_rows(centroids)


def compute_distribution_metrics(embeddings, labels) -> Dict[str, float]:
    """
    PR, ER and uniformity at image level and identity-centroid level.

    'max_rank_*' is the ceiling for PR and ER, min(N-1, D). Read the values
    against it, especially when there are few identities.
    """
    results = {}
    groups = {
        "image":    _to_unit_rows(embeddings),
        "identity": compute_identity_centroids(embeddings, labels),
    }
    for name, z in groups.items():
        results[f"PR_{name}"]         = compute_participation_ratio(z)
        results[f"ER_{name}"]         = compute_effective_rank(z)
        results[f"uniformity_{name}"] = compute_uniformity(z)
        results[f"max_rank_{name}"]   = min(len(z) - 1, z.shape[1])
    return results


# ── Master evaluate function ──────────────────────────────────────────────────

def evaluate(
    model,
    val_loader:    DataLoader,
    device:        torch.device,
    rank_k:        List[int]   = (1,),
    far_thresholds: List[float] = (0.0001,),
    distribution_only = False,
) -> Dict[str, float]:
    """
    Full evaluation pipeline.

    Returns a flat metrics dictionary ready for logging.
    """
    embeddings, labels = extract_embeddings(model, val_loader, device)

    metrics = {}
    if not distribution_only:
        metrics.update(compute_rank_k(embeddings, labels, k_list=rank_k))
        metrics.update(compute_vr_at_far(embeddings, labels, far_thresholds=far_thresholds))
        metrics.update(compute_silhouette_score(embeddings, labels))
        metrics.update(compute_eer(embeddings, labels))
        metrics.update(compute_distribution_metrics(embeddings, labels))
    else:
        metrics.update(compute_distribution_metrics(embeddings, labels))


    return metrics