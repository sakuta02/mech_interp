"""Локализация голов, перенос внимания и содержания по одному ребру."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from behavior import meta
from evaluate import token_scores


@dataclass
class Attention:
    z: torch.Tensor       # [2, head, d_head]
    probability: torch.Tensor  # [2, head, key_position]
    score: torch.Tensor
    value: torch.Tensor   # [2, key_position, kv_head, d_head]
    logits: torch.Tensor


def hook_name(layer, name):
    return f"blocks.{layer}.attn.hook_{name}"


def capture(lm, block, layer):
    captured = {}
    hooks = []

    for key in ("z", "pattern", "attn_scores", "v"):
        def read(act, hook, key=key):
            if key == "z":
                captured[key] = act[:, -1].float()
            elif key in {"pattern", "attn_scores"}:
                captured[key] = act[:, :, -1].float()
            else:
                captured[key] = act.float()
        hooks.append((hook_name(layer, key), read))
    ids = lm.tensor([block.examples[e, 1].call for e in range(2)])
    logits = lm.logits(ids, hooks)[:, -1]
    if set(captured) != {"z", "pattern", "attn_scores", "v"}:
        raise RuntimeError(f"Слой {layer}: не сработали хуки внимания, сняты {sorted(captured)}")
    p, v, z = (captured[k] for k in ("pattern", "v", "z"))
    if p.shape[1] % v.shape[2]:
        raise RuntimeError("Число Q-голов не делится на число KV-голов")
    p_normalized = p / p.sum(-1, keepdim=True)
    expanded = v.repeat_interleave(p.shape[1] // v.shape[2], dim=2)
    reconstructed = torch.einsum("bhs,bshd->bhd", p_normalized, expanded)
    if not torch.allclose(reconstructed, z, atol=.015, rtol=.025):
        raise RuntimeError(f"Слой {layer}: A·V не воспроизводит hook_z, "
                           f"max error={(reconstructed-z).abs().max().item():.4g}")
    return Attention(z, p_normalized, captured["attn_scores"], v, logits)


def edge_deltas(attn, first, head, pos):
    """Дельты выхода одной Q-головы при замене веса, V или обоих."""
    donor = 1 - first
    kv_head = head // (attn.z.shape[1] // attn.value.shape[2])
    v = attn.value[first, :, kv_head]
    p, p_donor = attn.probability[first, head, pos], attn.probability[donor, head, pos]
    scores = attn.score[first, head].clone()
    scores[pos] = -torch.inf
    rest = scores.softmax(-1) @ v
    dv = attn.value[donor, pos, kv_head] - v[pos]
    route = (p_donor - p) * (v[pos] - rest)
    return {
        "attention": route,
        "value": p * dv,
        "attention_value": route + p_donor * dv,
        "head_full": attn.z[donor, head] - attn.z[first, head],
    }


def evaluate(lm, block, layer, jobs, batch):
    for start in range(0, len(jobs), batch):
        chunk = jobs[start:start + batch]
        sample = lm.tensor([block.examples[j[0], 1].call for j in chunk])
        rows = list(range(len(chunk)))
        heads = [j[1] for j in chunk]
        delta = torch.stack([j[-1] for j in chunk])

        def edit_z(act, hook):
            act[rows, -1, heads] = (act[rows, -1, heads].float() + delta).to(act.dtype)
            return act

        logits = lm.logits(sample, [(hook_name(layer, "z"), edit_z)])[:, -1]
        z, lp, top, choices = token_scores(logits, list(block.token_ids))
        for i, job in enumerate(chunk):
            yield job, z[i], lp[i], top[i], choices[i]


def scan(lm, blocks, layers, cfg, log):
    progress = log.progress("поиск голов на val", len(blocks) * len(layers), 4)
    for count, (block, layer) in enumerate(((b, l) for b in blocks for l in layers), start=1):
        attn = capture(lm, block, layer)
        a, _, c, _ = block.roles
        base = attn.logits[:, block.token_ids[c]] - attn.logits[:, block.token_ids[a]]
        jobs = [(first, h, "head_full", attn.z[1 - first, h] - attn.z[first, h])
                for first in range(2) for h in range(attn.z.shape[1])]
        for (first, head, _, _), z, _, _, _ in evaluate(lm, block, layer, jobs, cfg.BATCH):
            gain = z[c] - z[a] - base[first].item()
            yield dict(block=block.id, layer=layer, head=head, first=first, gain=gain,
                       oriented_gain=gain * (1 if first == 0 else -1), n_heads=attn.z.shape[1])
        progress(count)


def choose_layers(patch_rows, count):
    selected = patch_rows.query("split == 'val' and factor == 'eligibility' and method == 'project' and alpha == 1")
    return selected.groupby("layer").margin_gain.mean().nlargest(count).index.tolist()


def choose_heads(scan_rows, cfg):
    scores = scan_rows.groupby(["layer", "head"]).oriented_gain.mean().sort_values(ascending=False)
    discovered = scores.head(cfg.HEADS)
    chosen = set(discovered.index)
    count = int(scan_rows.n_heads.iloc[0])
    rng = np.random.default_rng(cfg.SEED + 20)
    heads = []
    for layer, head in discovered.index:
        heads.append((int(layer), int(head), "selected", int(head)))
        others = [i for i in range(count) if (layer, i) not in chosen]
        if others:
            heads.append((int(layer), int(rng.choice(others)), "control", int(head)))
    return heads


def test(lm, blocks, heads, cfg, log):
    head_groups = {}
    for layer, head, group, picked_for in heads:
        head_groups.setdefault(layer, []).append((head, group, picked_for))
    progress = log.progress("перенос внимания и V", len(blocks) * len(head_groups), 4)
    for count, (block, layer) in enumerate(((b, l) for b in blocks for l in head_groups), start=1):
        attn = capture(lm, block, layer)
        a, _, c, _ = block.roles
        pos = block.examples[0, 1].positions[c]
        ref = block.examples[0, 1].positions[a]
        base = attn.logits[:, block.token_ids[c]] - attn.logits[:, block.token_ids[a]]
        jobs = []
        for head, group, picked_for in head_groups[layer]:
            for first in range(2):
                jobs += [(first, head, method, group, picked_for, delta)
                         for method, delta in edge_deltas(attn, first, head, pos).items()]
        for (first, head, method, group, picked_for, delta), z, lp, top, choice in evaluate(
                lm, block, layer, jobs, cfg.BATCH):
            gap = z[c] - z[a]
            shift = base[1 - first].item() - base[first].item()
            change = gap - base[first].item()
            score_gap = attn.score[:, head, pos] - attn.score[:, head, ref]
            yield dict(**meta(block, (first, 1)), layer=layer, head=head, group=group, chosen_head=picked_for,
                       method=method, delta_norm=delta.norm().item(), probability=attn.probability[first, head, pos].item(),
                       donor_probability=attn.probability[1 - first, head, pos].item(),
                       score_gap=score_gap[first].item(), donor_score_gap=score_gap[1 - first].item(),
                       base_gap=base[first].item(), gap=gap, natural_gap_shift=shift, gain=change,
                       oriented_gain=change * (1 if first == 0 else -1),
                       candidate_top=top == block.token_ids[c], candidate_top_restricted=choice == c,
                       candidate_logp=lp[c])
        progress(count)


def run(lm, validation, held_out, patch_rows, cfg, out, log):
    layers = choose_layers(patch_rows, cfg.HEAD_LAYERS)
    scans = pd.DataFrame(scan(lm, validation[:cfg.HEAD_SCAN_BLOCKS], layers, cfg, log))
    scans.to_csv(out / "head_search.csv", index=False)
    heads = choose_heads(scans, cfg)
    pd.DataFrame(heads, columns=["layer", "head", "group", "chosen_head"]).to_csv(
        out / "head_selection.csv", index=False)
    rows = pd.DataFrame(test(lm, held_out, heads, cfg, log))
    rows.to_csv(out / "circuit_raw.csv", index=False)
    return rows
