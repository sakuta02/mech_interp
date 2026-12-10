"""Снятие состояний и линейные пробы пригодности и порядка."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from evaluate import token_scores


@dataclass
class Observation:
    h: torch.Tensor
    z: np.ndarray
    lp: np.ndarray
    top: list
    choice: list


def observe(lm, block, layers):
    examples = list(block.examples.values())
    sites = (*examples[0].positions, -1)
    index = {layer: i for i, layer in enumerate(layers)}
    h = torch.empty(len(layers), 4, len(sites), lm.model.cfg.d_model,
                    device=lm.device, dtype=torch.bfloat16)

    def read(act, hook):
        h[index[hook.layer()]] = act[:, sites]

    ids = lm.tensor([ex.call for ex in examples])
    hooks = [(f"blocks.{layer}.hook_resid_pre", read) for layer in layers]
    logits = lm.logits(ids, hooks)[:, -1]
    z, lp, top, choice = token_scores(logits, list(block.token_ids))
    return Observation(h.cpu(), np.array(z), np.array(lp), top, choice)


def unit(x):
    norm = np.linalg.norm(x)
    return x / norm if norm else x


def fit_linear(design):
    """Симметричная попарная логистическая проба без свободного члена."""
    x = np.asarray(design, np.float32)
    scale = max(float(np.sqrt(np.square(x).mean())), 1e-8)
    x = x / scale

    def objective(w):
        w = w.astype(np.float32)
        s = x @ w
        return float(np.logaddexp(0., -s).mean() + .05 * (w @ w)), (
            -(x.T @ expit(-s)) / len(x) + .1 * w)

    result = minimize(objective, np.zeros(x.shape[1], dtype=np.float64),
                      jac=True, method="L-BFGS-B", options={"maxiter": 70})
    if not np.isfinite(result.fun):
        raise ValueError(f"Ошибка подгонки пробы: {result.message}")
    return result.x.astype(np.float32) / scale


def rank_pairs(ex):
    order = [i for i in ex.order if ex.eligible[i]]
    return list(combinations(order, 2))


def slot_design(rows, center, shuffled_seed=None):
    """Один вектор коэффициентов на каждую из четырёх позиций записи."""
    signed = np.ones(len(rows), dtype=np.float32)
    if shuffled_seed is not None:
        rng = np.random.default_rng(shuffled_seed)
        signed[rng.permutation(len(rows))[:len(rows) // 2]] = -1.
    d = len(center)
    x = np.zeros((len(rows), 4, d), dtype=np.float32)
    for k, (h, first, second) in enumerate(rows):
        v = (h - center) * signed[k]
        x[k, first], x[k, second] = v, -v
    return fit_linear(x.reshape(len(rows), -1)).reshape(4, d)


def fit(captures, layers, cfg, log):
    parameters = {}
    progress = log.progress("обучение направлений и проб", len(layers), 8)
    rng = np.random.default_rng(cfg.SEED + 12)
    shuffled = rng.permutation(cfg.FIT * 2)
    for idx, layer in enumerate(layers):
        e, r, name_pairs, slot_rank, slot_eligible, centers = [], [], [], [], [], []
        for block, obs in captures:
            h = obs.h[idx].float().numpy().reshape(2, 2, 5, -1)
            if block.family in {"cross", "gate"}:
                signs = np.where(block.examples[1, 0].eligible, 1, -1)
                e.append(((h[1, :, :4] - h[0, :, :4]) * signs[None, :, None]).mean(axis=(0, 1)))
            if block.family == "cross":
                for first in range(2):
                    ex = block.examples[first, 0]
                    donor = block.examples[first, 1]
                    for i in range(4):
                        if ex.eligible[i]:
                            sign = np.sign(donor.priority[i] - ex.priority[i])
                            r.append((h[first, 1, i] - h[first, 0, i]) * sign)
            for (first, rank), ex in block.examples.items():
                slot = h[first, rank, 4]
                centers.append(slot)
                for i, j in rank_pairs(ex):
                    name_pairs.append(h[first, rank, i] - h[first, rank, j])
                    slot_rank.append((slot, i, j))
                for i in range(4):
                    for j in range(4):
                        if ex.eligible[i] and not ex.eligible[j]:
                            slot_eligible.append((slot, i, j))
        center = np.mean(centers, axis=0)
        e = np.array(e, np.float32)
        r = np.array(r, np.float32).reshape(cfg.FIT, -1, len(center)).mean(axis=1)
        e_signs = np.ones(len(e), dtype=np.float32)
        e_signs[shuffled[:len(e) // 2]] = -1
        r_signs = np.zeros(len(r), dtype=np.float32)
        r_order = rng.permutation(len(r))
        r_signs[r_order[:len(r) // 2 * 2:2]] = -1
        r_signs[r_order[1:len(r) // 2 * 2:2]] = 1
        name_labels = np.ones(len(name_pairs), dtype=np.float32)
        name_labels[rng.permutation(len(name_pairs))[:len(name_pairs) // 2]] = -1
        parameters[layer] = {
            "eligibility": unit(e.mean(axis=0)),
            "priority": unit(r.mean(axis=0)),
            "eligibility_shuffle": unit(e_signs @ e),
            "priority_shuffle": unit(r_signs @ r),
            "name_rank": fit_linear(name_pairs),
            "name_rank_shuffle": fit_linear(np.asarray(name_pairs) * name_labels[:, None]),
            "slot_rank": slot_design(slot_rank, center),
            "slot_rank_shuffle": slot_design(slot_rank, center, cfg.SEED + 15),
            "slot_eligibility": slot_design(slot_eligible, center),
            "slot_eligibility_shuffle": slot_design(slot_eligible, center, cfg.SEED + 16),
            "center": center,
        }
        progress(idx + 1)
    return parameters


def accuracy(score, pairs):
    return float(np.mean([1. if score[i] > score[j] else .5 if score[i] == score[j] else 0.
                          for i, j in pairs]))


def read_rows(block, obs, parameters):
    """Отложенные попарные метрики и полная проверка перестановки запасных."""
    for idx, (layer, p) in enumerate(parameters.items()):
        h = obs.h[idx].float().numpy()
        rank_scores = {
            "name_rank": h[:, :4] @ p["name_rank"],
            "name_rank_shuffle": h[:, :4] @ p["name_rank_shuffle"],
            "slot_rank": (h[:, 4] - p["center"]) @ p["slot_rank"].T,
            "slot_rank_shuffle": (h[:, 4] - p["center"]) @ p["slot_rank_shuffle"].T,
            "position": np.tile(-np.arange(4), (4, 1)),
            "logit": obs.z,
            "priority_direction": h[:, :4] @ p["priority"],
        }
        eligibility = {
            "eligibility_direction": h[:, :4] @ p["eligibility"],
            "eligibility_direction_shuffle": h[:, :4] @ p["eligibility_shuffle"],
            "slot_eligibility": (h[:, 4] - p["center"]) @ p["slot_eligibility"].T,
            "slot_eligibility_shuffle": (h[:, 4] - p["center"]) @ p["slot_eligibility_shuffle"].T,
        }
        for method, matrix in rank_scores.items():
            vals = [accuracy(score, rank_pairs(ex)) for score, ex in zip(matrix, block.examples.values())]
            yield dict(block=block.id, split=block.split, family=block.family, layer=layer,
                       method=method, metric="rank_pairwise", value=float(np.mean(vals)))
            exact = [all(score[i] > score[j] for i, j in rank_pairs(ex))
                     for score, ex in zip(matrix, block.examples.values())]
            yield dict(block=block.id, split=block.split, family=block.family, layer=layer,
                       method=method, metric="rank_exact", value=float(np.mean(exact)))
            if block.family == "backup":
                _, b, c, _ = block.roles
                yield dict(block=block.id, split=block.split, family=block.family, layer=layer,
                           method=method, metric="backups_both", value=float(
                               matrix[0, b] > matrix[0, c] and matrix[1, c] > matrix[1, b]))
        for method, matrix in eligibility.items():
            vals = [accuracy(score, [(i, j) for i in range(4) for j in range(4)
                                     if ex.eligible[i] and not ex.eligible[j]])
                    for score, ex in zip(matrix, block.examples.values())]
            yield dict(block=block.id, split=block.split, family=block.family, layer=layer,
                       method=method, metric="eligibility_pairwise", value=float(np.mean(vals)))
        if block.family in {"cross", "gate"}:
            _, _, candidate, _ = block.roles
            for key, method in (("priority", "priority_direction"), ("priority_shuffle", "priority_direction_shuffle")):
                s = h[:, candidate] @ p[key]
                for first in range(2):
                    ex = block.examples[first, 0]
                    d = (s[2 * first + 1] - s[2 * first]) * np.sign(
                        block.examples[first, 1].priority[candidate] - ex.priority[candidate])
                    yield dict(block=block.id, split=block.split, family=block.family, layer=layer, method=method,
                               metric="priority_eligible" if ex.eligible[candidate] else "priority_ineligible",
                               value=float(.5 + .5 * np.sign(d)))
