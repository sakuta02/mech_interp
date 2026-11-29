"""Уже записанный город: парное чтение, перенос направления и полный патч слота."""
import pandas as pd
import torch

from data import used_groups
from evaluate import Condition, run_edits, token_scores
from vectors import fit, match_norm, random_like, separation


def states(lm, trip, kind, with_logits):
    ids = trip.prompts[kind].call
    h, logits = lm.states(ids, [-1], with_logits)
    return h[:, 0], logits


def conditions(kind, direction, random, shuffled, target, cfg):
    sign = 1 if kind == "unused" else -1
    for alpha in cfg.ALPHAS:
        yield Condition("steer", alpha, (-1,), (sign * alpha * direction)[None])
    for name, v in (("random", random), ("shuffled", shuffled), ("reverse", -direction)):
        yield Condition(name, cfg.CTRL_ALPHA, (-1,), (sign * cfg.CTRL_ALPHA * v)[None])
    yield Condition("patch", 0.0, (-1,), target[None], replace=True)


def make_rows(meta, layer, names, scores, tokens, base):
    zs, lps, tops, _ = scores
    for (name, a), z, lp, top in zip(names, zs, lps, tops):
        margin = z[0] - z[1]
        yield dict(meta, layer=layer, condition=name, alpha=a, answer_token=top,
                   logp_destination=lp[0], logp_layover=lp[1], logp_origin=lp[2], margin=margin,
                   top_destination=int(top == tokens[0]), top_layover=int(top == tokens[1]),
                   top_origin=int(top == tokens[2]), top_other_token=int(top not in tokens),
                   gain_destination=lp[0] - base[1][0][0],
                   margin_shift=margin - (base[0][0][0] - base[0][0][1]))


def run(lm, cfg, cities, layers, out, log):
    groups = iter(used_groups(lm, cfg, cities))
    progress = log.progress("used · калибровка", cfg.USED_FIT, every=12)
    deltas = []
    for i in range(1, cfg.USED_FIT + 1):
        trips = next(groups)
        delta = torch.stack([states(lm, trip, "used", False)[0] - states(lm, trip, "unused", False)[0]
                             for trip in trips]).mean(0)
        deltas.append(delta[None])
        progress(i)
    fitted, null = fit(deltas, lm.device, cfg.SEED + 20)
    direction = fitted[0]
    random = match_norm(random_like(direction, cfg.SEED + 21), direction)
    shuffled = match_norm(null[0], direction)
    torch.save(direction.cpu(), out / "used_vector.pt")
    readout = []
    progress = log.progress("used · вмешательства", cfg.USED_TEST, every=6)
    for i, trips in enumerate(groups, 1):
        rows = []
        for trip in trips:
            meta = dict(group=trip.group, **trip.cities, order=" ".join(trip.order))
            tokens = [lm.enc(trip.cities[k])[0] for k in ("destination", "layover", "origin")]
            h, logits = {}, {}
            for kind in ("correct", "unused", "used"):
                h[kind], logits[kind] = states(lm, trip, kind, True)
            delta = h["used"] - h["unused"]
            proj = separation(delta, direction).cpu().tolist()
            readout.extend(dict(meta, layer=l, projection=proj[l], vector_norm=norm)
                           for l, norm in zip(layers, direction[list(layers)].norm(dim=-1).cpu().tolist()))
            correct = logits["correct"].argmax().item() == tokens[0]
            for kind in logits:
                ids = trip.prompts[kind].call
                history = dict(meta, history=kind, correct_context_ok=correct, slot_position=len(ids) - 1)
                base = token_scores(logits[kind][None], tokens)
                rows.extend(make_rows(history, -1, [("base", 0.0)], base, tokens, base))
                if kind == "correct":
                    continue
                source = "used" if kind == "unused" else "unused"
                for l in layers:
                    if l == 0:
                        continue
                    cond = list(conditions(kind, direction[l], random[l], shuffled[l], h[source][l], cfg))
                    for active, z in run_edits(lm, ids, l, cond, cfg.BATCH):
                        rows.extend(make_rows(history, l, [(c.name, c.alpha) for c in active],
                                              token_scores(z, tokens), tokens, base))
        pd.DataFrame(rows).to_csv(out / "used_raw.csv", mode="a", header=i == 1, index=False)
        progress(i)
    pd.DataFrame(readout).to_csv(out / "used_readout.csv", index=False)
