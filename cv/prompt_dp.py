# Copied unchanged from kirilltym's notebook "LoRA + GLM | Exact Prompt Matching in 2^18 Sets" (Apache-2.0),
# https://www.kaggle.com/code/kirilltym/lora-glm-exact-prompt-matching-in-2-18-sets
"""Exact posterior over distinct authors for one inferred prompt. NumPy only."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=4)
def _levels(n_classes):
    """Sort bit masks by size. Store a local row index for each mask."""
    masks = np.arange(1 << n_classes, dtype=np.int32)
    bits = 1 << np.arange(n_classes, dtype=np.int32)
    size = np.zeros(len(masks), dtype=np.uint8)
    for bit in bits:
        size[bit : 2 * bit] = size[:bit] + 1
    levels = tuple(masks[size == k] for k in range(n_classes + 1))
    slot = np.empty_like(masks)
    for layer in levels:
        slot[layer] = np.arange(len(layer))
    return levels, bits, slot


@lru_cache(maxsize=36)
def _edges(n_classes, k):
    """Each k-set has k incoming edges, one for each possible last author."""
    levels, bits, slot = _levels(n_classes)
    child = levels[k]
    used = (child[:, None] & bits) != 0
    labels = np.nonzero(used)[1].reshape(-1, k).astype(np.int32)
    parents = slot[child[:, None] ^ bits[labels]]
    return parents, labels


def distinct_marginals(unary, terminal=None):
    """Return row probabilities. Terminal scores may depend on the unordered label set."""
    scores = np.asarray(unary, dtype=np.float64)
    n, classes = scores.shape
    if not 1 <= n <= classes <= 18 or not np.isfinite(scores).all():
        raise ValueError("Expected 1 to 18 rows, at least as many labels and finite scores")

    # Forward pass. Keep the conditional P(last author | child set) for the return trip.
    log_weight = np.zeros(1)
    trace = []
    for row in range(n):
        parents, labels = _edges(classes, row + 1)
        incoming = log_weight[parents] + scores[row, labels]
        peak = incoming.max(axis=1)
        mass = np.exp(incoming - peak[:, None])
        total = mass.sum(axis=1)
        log_weight = peak + np.log(total)
        trace.append((parents, labels, mass / total[:, None]))

    # Every order ending in the same set gets the same adjustment.
    if terminal is not None:
        log_weight += terminal(labels)
    posterior = np.exp(log_weight - log_weight.max())
    posterior /= posterior.sum()

    # Reverse pass. Sum the edge probabilities by author and then by predecessor.
    result = np.empty_like(scores)
    for row in range(n - 1, -1, -1):
        parents, labels, transition = trace.pop()
        flow = (posterior[:, None] * transition).ravel()
        result[row] = np.bincount(labels.ravel(), weights=flow, minlength=classes)
        posterior = np.bincount(parents.ravel(), weights=flow)
    return result


def gaussian_log_marginals(U, centers, lam, temperature=1.0):
    """Integrate a shared diagonal Gaussian prompt effect, then sum all injective assignments."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    u = np.asarray(U, dtype=np.float64)
    m = np.asarray(centers, dtype=np.float64)
    gamma = lam / (1 + len(u) * lam)
    # Expand the shared squared norm. Put its linear part in the row scores.
    linear = m @ (gamma * u.sum(axis=0))
    unary = (u @ m.T - 0.5 * (m * m).sum(axis=1) - linear) / temperature
    gram = (m * gamma) @ m.T

    def shared_score(used):
        if len(u) == len(m):
            return 0.0  # all paths use all centers
        # Sum pair contributions in blocks to keep peak memory independent of feature width.
        bonus = np.zeros(len(used))
        for cls in used.T:
            bonus += gram[cls[:, None], used].sum(axis=1)
        return 0.5 * bonus / temperature

    return np.log(np.maximum(distinct_marginals(unary, shared_score), 1e-300))