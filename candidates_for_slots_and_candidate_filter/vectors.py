"""Парные разности средних, геометрия направлений и контроли."""
import numpy as np
import torch
import torch.nn.functional as F


def fit(deltas, device, seed):
    """Усредняет контрасты по блокам и сохраняет контроль со сбалансированной сменой знаков."""
    n = len(deltas)
    order = np.random.default_rng(seed).permutation(n)
    weights = [0] * n
    for i, j in enumerate(order[:2 * (n // 2)]):
        weights[j] = 1 if i % 2 == 0 else -1
    values = torch.stack(deltas)
    w = torch.tensor(weights, device=device)
    return values.mean(0), (values * w[:, None, None, None]).mean(0)


def random_like(value, seed):
    """Одно воспроизводимое гауссово направление на слой."""
    rng = np.random.default_rng(seed)
    return torch.as_tensor(rng.standard_normal(value.shape, dtype=np.float32), device=value.device)


def match_norm(value, reference):
    """Приводит норму value к норме reference, оставляя нулевые строки нулевыми."""
    return F.normalize(value, dim=-1) * reference.norm(dim=-1, keepdim=True)


def cosine(a, b):
    return F.cosine_similarity(a, b, dim=-1)


def separation(delta, direction):
    """Ориентированная разница проекций двух парных активаций."""
    return (delta * F.normalize(direction, dim=-1)).sum(dim=-1)
