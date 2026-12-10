"""Подходящий тип и выбор объекта: чтение, стиринг и жадная генерация."""
import re

import pandas as pd
import torch

from data import ROLES, pool_groups
from evaluate import Condition, run_edits, token_scores
from model import RESID, edit
from prompts import CALL_END, CLOSE, TOOLS
from vectors import cosine, fit, match_norm, random_like, separation


CONTRASTS = ("pool", "filter", "pool_chosen", "filter_other")


def contrasts(h):
    other, chosen_other, backup, selected = h.unbind(1)
    return torch.stack((backup - other, selected - backup, selected - chosen_other, chosen_other - other))


def conditions(pos, p, f, sp, sf, rng_p, rng_f, rng_sum, cfg):
    other, _, backup, selected = (pos[k] for k in ROLES)
    both = p + f
    for a in cfg.ALPHAS:
        yield Condition("pool", a, (other,), (a * p)[None])
        yield Condition("filter", a, (other,), (a * f)[None])
        yield Condition("sum", a, (other,), (a * both)[None])
        yield Condition("remove_pool", a, (selected,), (-a * p)[None])
        yield Condition("swap_filter", a, (selected, backup), a * torch.stack((-f, f)))
    a = cfg.CTRL_ALPHA
    for name, v in (
        ("filter_norm_sum", match_norm(f, both)),
        ("random_pool", rng_p),
        ("random_filter", rng_f),
        ("random_sum", rng_sum),
        ("shuffle_sum", match_norm(sp + sf, both)),
        ("minus_sum", -both),
    ):
        yield Condition(name, a, (other,), (a * v)[None])
    yield Condition("random_swap", a, (selected, backup), a * torch.stack((-rng_f, rng_f)))
    yield Condition("remove_filter", a, (selected,), (-a * f)[None])
    yield Condition("add_filter_backup", a, (backup,), (a * f)[None])
    yield Condition("random_remove_pool", a, (selected,), (-a * rng_p)[None])


def make_rows(meta, layer, names, scores, tokens, base):
    zs, lps, tops, among = scores
    for (name, a), z, lp, top, winner in zip(names, zs, lps, tops, among):
        row = dict(meta, layer=layer, condition=name, alpha=a, answer_token=top,
                   among_candidates=ROLES[winner], base_ok=base[2][0] == tokens[3])
        for i, role in enumerate(ROLES):
            row[f"logit_{role}"] = z[i]
            row[f"logp_{role}"] = lp[i]
            row[f"top_{role}"] = int(top == tokens[i])
            row[f"gain_{role}"] = lp[i] - base[1][0][i]
            row[f"margin_shift_{role}"] = (z[i] - z[3]) - (base[0][0][i] - base[0][0][3])
        row["top_other_token"] = int(top not in tokens)
        yield row


def generation(lm, ex, cfg, p, f):
    """Проверяет свободный вызов и генерацию полного значения из начала вызова."""
    layer = cfg.GEN_LAYER
    stopper = lm.enc(CLOSE)
    tool_end = lm.enc(CALL_END)
    free = lm.greedy(ex.prompt.ids, cfg.GEN_TOKENS, stop=tool_end if len(tool_end) == 1 else ())
    key = next(iter(TOOLS[ex.tool][1]))
    m = re.search(fr'<function name="{ex.tool}">\s*<param name="{key}">(.*?)</param>', free, re.S)
    yield "free", 0.0, free, m[1].strip() if m else None
    pos = ex.prompt.pos["backup_other"]
    a = cfg.CTRL_ALPHA
    for name, v in (("base", None), ("pool", p), ("filter", f), ("sum", p + f),
                    ("filter_norm_sum", match_norm(f, p + f))):
        hooks = [] if v is None else [(RESID(layer), edit([0], [pos], (a * v)[None]))]
        text = lm.greedy(ex.prompt.call, cfg.GEN_TOKENS, hooks, stop=stopper if len(stopper) == 1 else ())
        value, sep, _ = text.partition(CLOSE)
        yield name, 0.0 if v is None else a, text, value.strip() if sep else None


def run(lm, cfg, words, layers, out, log):
    blocks = iter(pool_groups(lm, cfg, words))
    progress = log.progress("pool · калибровка", cfg.POOL_FIT, every=10)
    deltas = []
    for i in range(1, cfg.POOL_FIT + 1):
        block = next(blocks)
        hs = [lm.states(ex.prompt.ids, [ex.prompt.pos[k] for k in ROLES])[0] for ex in block]
        deltas.append(torch.stack([contrasts(h) for h in hs]).mean(0))
        progress(i)
    dirs, shuffled = fit(deltas, lm.device, cfg.SEED + 10)
    p, f, p_ch, f_other = dirs
    sp, sf = shuffled[:2]
    geom = pd.DataFrame(dict(layer=range(lm.n_layers), norm_pool=p.norm(dim=-1).cpu().tolist(),
                             norm_filter=f.norm(dim=-1).cpu().tolist(),
                             norm_sum=(p + f).norm(dim=-1).cpu().tolist(),
                             cosine_pool_filter=cosine(p, f).cpu().tolist(),
                             cosine_pool_across_choice=cosine(p, p_ch).cpu().tolist(),
                             cosine_filter_across_type=cosine(f, f_other).cpu().tolist()))
    geom.to_csv(out / "pool_geometry.csv", index=False)
    torch.save({k: v.cpu() for k, v in zip(CONTRASTS, dirs)}, out / "pool_vectors.pt")
    rp, rf, rs = [match_norm(random_like(v, cfg.SEED + 11 + i), v)
                  for i, v in enumerate((p, f, p + f))]
    gen, readout, seen, base_correct = [], [], 0, 0
    progress = log.progress("pool · вмешательства", cfg.POOL_TEST + 2 * cfg.POOL_TRANSFER, every=4)
    for i, block in enumerate(blocks, 1):
        rows = []
        for ex in block:
            meta = dict(group=ex.group, split=ex.split, rotation=ex.rotation, tool=ex.tool,
                        **ex.words, **{f"position_{k}": v for k, v in ex.prompt.pos.items()})
            tokens = [lm.enc(ex.words[k])[0] for k in ROLES]
            h, logits = lm.states(ex.prompt.call, [ex.prompt.pos[k] for k in ROLES], with_logits=True)
            d = contrasts(h)
            read = torch.stack([separation(e, direction) for e, direction in zip(d, (p, f, p, f))])
            vals = read[:, layers].cpu().tolist()
            readout.extend(dict(meta, layer=l, **{k: vals[j][t] for j, k in enumerate(CONTRASTS)})
                           for t, l in enumerate(layers))
            base = token_scores(logits[None], tokens)
            rows.extend(make_rows(meta, -1, [("base", 0.0)], base, tokens, base))
            seen += 1
            base_correct += base[2][0] == tokens[3]
            for l in layers:
                if l == 0:
                    continue
                cond = list(conditions(ex.prompt.pos, p[l], f[l], sp[l], sf[l], rp[l], rf[l], rs[l], cfg))
                for active, logits in run_edits(lm, ex.prompt.call, l, cond, cfg.BATCH):
                    names = [(c.name, c.alpha) for c in active]
                    rows.extend(make_rows(meta, l, names, token_scores(logits, tokens), tokens, base))
            if ex.split == "iid" and ex.rotation == 0 and i <= cfg.GEN_EXAMPLES:
                for name, alpha, text, value in generation(lm, ex, cfg, p[cfg.GEN_LAYER], f[cfg.GEN_LAYER]):
                    outcome = next((role for role in ROLES if ex.words[role] == value),
                                   "other" if value is not None else "unparsed")
                    gen.append(dict(meta, condition=name, alpha=alpha, layer=cfg.GEN_LAYER,
                                    completion=text, value=value, outcome=outcome))
        pd.DataFrame(rows).to_csv(out / "pool_raw.csv", mode="a", header=i == 1, index=False)
        progress(i, f"верных ответов без вмешательства {base_correct}/{seen}")
    pd.DataFrame(readout).to_csv(out / "pool_readout.csv", index=False)
    pd.DataFrame(gen).to_csv(out / "pool_generation.csv", index=False)
