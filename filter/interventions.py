"""Натуральные проекции на направления и парные контроли."""
import numpy as np
import torch

from behavior import meta
from evaluate import Condition, run_edits, token_scores


def project(delta, direction):
    return (delta @ direction).unsqueeze(-1) * direction


def same_norm(direction, delta):
    norm = direction.norm()
    return direction / torch.where(norm > 0, norm, 1.) * delta.norm(dim=-1, keepdim=True)


def summarize(block, obs, key, z, lp, top, choice, target, reference):
    idx = 2 * key[0] + key[1]
    contenders = [i for i in range(4) if i != target]
    base = obs.z[idx]
    return dict(**meta(block, key), correct=top == block.token_ids[target],
                correct_restricted=choice == target, target=block.names[target],
                base_prediction=block.names[obs.choice[idx]], prediction=block.names[choice],
                reference=block.names[reference], top_id=top,
                target_logit=z[target], target_logp=lp[target],
                target_gain=z[target] - base[target], target_logp_gain=lp[target] - obs.lp[idx, target],
                margin=z[target] - max(z[i] for i in contenders),
                margin_gain=(z[target] - max(z[i] for i in contenders))
                - (base[target] - max(base[i] for i in contenders)),
                reference_gap=z[target] - z[reference],
                reference_gain=(z[target] - z[reference]) - (base[target] - base[reference]),
                logits=" ".join(map(str, z)), logps=" ".join(map(str, lp)))


def dose_conditions(positions, delta, direction, shuffled, random, cfg):
    shift = project(delta, direction)
    yield from (Condition("project", a, positions, a * shift) for a in cfg.ALPHAS if a)
    yield Condition("full", 1., positions, delta)
    yield Condition("random", 1., positions, same_norm(random, shift))
    yield Condition("shuffle", 1., positions, same_norm(shuffled, shift))


def cases(block):
    a, b, c, _ = block.roles
    if block.family == "cross":
        for first, rank in block.examples:
            recipient = first, rank
            source = 1 - first, 1 - rank
            for factor, pure in (("eligibility", (1 - first, rank)), ("priority", (first, 1 - rank))):
                yield recipient, source, factor, (0, 1, 2, 3), block.examples[pure].winner, pure
            yield recipient, source, "joint", (0, 1, 2, 3), block.examples[source].winner, None
    if block.family == "gate":
        for first, rank in block.examples:
            recipient, source = (first, rank), (first, 1 - rank)
            yield recipient, source, "gate", (c,), c, None
    if block.family == "backup":
        for rank in range(2):
            recipient, source = (1, rank), (1, 1 - rank)
            yield recipient, source, "fallback", (b, c), block.examples[source].winner, None


def prepare(parameters, lm, seed):
    prepared = {}
    rng = np.random.default_rng(seed)
    for layer, p in parameters.items():
        e, r = p["eligibility"], p["priority"]
        u, s, _ = np.linalg.svd(np.stack((e, r), axis=1), full_matrices=False)
        basis = u[:, s > 1e-5]
        prepared[layer] = {
            k: lm.tensor(v) for k, v in p.items()
            if k in {"eligibility", "priority", "eligibility_shuffle", "priority_shuffle"}
        }
        prepared[layer]["basis"] = lm.tensor(basis)
        prepared[layer]["random"] = lm.tensor(rng.standard_normal(len(e), dtype=np.float32))
    return prepared


def run(lm, block, obs, parameters, cfg):
    h = obs.h.to(device=lm.device, dtype=torch.float32).reshape(len(parameters), 2, 2, 5, -1)
    a, _, c, _ = block.roles
    for layer_index, (layer, p) in enumerate(parameters.items()):
        if not layer:
            continue
        jobs, details = [], []
        for key, source, factor, sites, target, pure in cases(block):
            ex = block.examples[key]
            positions = tuple(ex.positions[i] for i in sites)
            layer_h = h[layer_index]
            delta = layer_h[source][list(sites)] - layer_h[key][list(sites)]
            reference = a if factor == "gate" else ex.winner
            if factor == "joint":
                basis = p["basis"]
                conditions = (Condition("project", 1., positions, (delta @ basis) @ basis.T),
                              Condition("full", 1., positions, delta))
            else:
                direction = "priority" if factor in {"gate", "fallback"} else factor
                u = p[direction]
                conditions = list(dose_conditions(positions, delta, u, p[f"{direction}_shuffle"], p["random"], cfg))
                if pure is not None:
                    pure_delta = layer_h[pure][list(sites)] - layer_h[key][list(sites)]
                    conditions.append(Condition("full_pure", 1., positions, pure_delta))
                if factor == "gate":
                    first, rank = key
                    other = (layer_h[1 - first, 1 - rank, c] - layer_h[1 - first, rank, c]) @ u
                    signed = (delta @ u)
                    shared = signed.sign() * torch.minimum(signed.abs(), other.abs())
                    conditions.append(Condition("matched", 1., positions, shared[:, None] * u))
            idx = 2 * key[0] + key[1]
            flags = dict(factor=factor, layer=layer, donor_first=source[0], donor_rank=source[1],
                         target_eligible=ex.eligible[target], recipient_correct=obs.top[idx] == block.token_ids[ex.winner],
                         donor_correct=obs.top[2 * source[0] + source[1]]
                         == block.token_ids[block.examples[source].winner],
                         donor_distance=delta.norm().item())
            yield dict(**summarize(block, obs, key, obs.z[idx], obs.lp[idx], obs.top[idx], obs.choice[idx],
                                   target, reference), **flags, method="base", alpha=0.,
                       step_norm=0., max_norm_ratio=0.)
            for cond in conditions:
                natural = (pure_delta if cond.name == "full_pure" else delta).norm(dim=-1)
                jobs.append((cond, ex.call))
                details.append((key, target, reference, flags, natural))
        for start, logits in run_edits(lm, layer, jobs, cfg.BATCH):
            z, lp, top, choice = token_scores(logits, list(block.token_ids))
            for i, job in enumerate(jobs[start:start + len(z)]):
                cond, _ = job
                key, target, reference, flags, natural = details[start + i]
                actual = cond.values.norm(dim=-1)
                ratio = torch.where(natural > 0, actual / natural, 0).max().item()
                yield dict(**summarize(block, obs, key, z[i], lp[i], top[i], choice[i], target, reference),
                           **flags, method=cond.name, alpha=cond.alpha, step_norm=cond.values.norm().item(),
                           max_norm_ratio=ratio)
