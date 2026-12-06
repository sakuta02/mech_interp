"""Оценка готового префикса и свободного XML-вызова."""
import re

from data import CLOSE


VENUE = re.compile(r'<function\s+name="reserve_table"\s*>\s*<param\s+name="venue"\s*>([^<]+)</param>\s*</function>')


def meta(block, key):
    return dict(block=block.id, split=block.split, family=block.family, first=key[0], rank=key[1])


def base_rows(block, obs):
    for i, (key, ex) in enumerate(block.examples.items()):
        ranked = sorted(range(4), key=obs.z[i].__getitem__, reverse=True)
        allowed = [k for k in ranked if ex.eligible[k]]
        expected = [k for k in ex.order if ex.eligible[k]]
        last_allowed = min(obs.z[i, k] for k in allowed)
        first_rejected = max(obs.z[i, k] for k in ranked if not ex.eligible[k])
        row = dict(**meta(block, key), expected=block.names[ex.winner], top_id=obs.top[i],
                   picked=block.names[obs.choice[i]], correct=obs.top[i] == block.token_ids[ex.winner],
                   correct_restricted=obs.choice[i] == ex.winner, eligible_order=allowed == expected,
                   all_eligible_above=last_allowed > first_rejected,
                   eligible_order_strict=allowed == expected and all(
                       obs.z[i, a] > obs.z[i, b] for a, b in zip(expected, expected[1:])),
                   rank_names=" ".join(block.names[k] for k in ranked))
        for k, name in enumerate(block.names):
            row.update({f"name_{k}": name, f"eligible_{k}": ex.eligible[k],
                        f"priority_{k}": ex.priority[k], f"logit_{k}": obs.z[i, k], f"logp_{k}": obs.lp[i, k]})
        yield row


def generate(lm, block, cfg):
    exs = list(block.examples.values())
    x = lm.tensor([ex.chat for ex in exs])
    tokens = lm.model.generate(x, max_new_tokens=cfg.GEN_TOKENS, do_sample=False,
                               return_type="tokens", stop_strings=CLOSE, verbose=False)
    for (key, ex), seq in zip(block.examples.items(), tokens):
        raw = lm.tok.decode(seq[len(ex.chat):])
        match = VENUE.search(raw)
        value = match[1].strip() if match else ""
        yield dict(**meta(block, key), expected=block.names[ex.winner], value=value,
                   parsed=bool(match), correct=value == block.names[ex.winner], raw=raw, user=ex.user)
