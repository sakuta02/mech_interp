"""Пакетные вмешательства и оценка токенных продолжений."""
from dataclasses import dataclass

import torch

from model import RESID, edit


@dataclass
class Condition:
    name: str
    alpha: float
    positions: tuple
    values: torch.Tensor
    replace: bool = False


def run_edits(lm, ids, layer, conditions, batch):
    """Вычисляет последние логиты, объединяя вмешательства одного слоя."""
    x = lm.tensor([ids])
    for start in range(0, len(conditions), batch):
        chunk = conditions[start:start + batch]
        for replace in (False, True):
            active = [c for c in chunk if c.replace == replace]
            if not active:
                continue
            rows = [i for i, c in enumerate(active) for _ in c.positions]
            pos = [p for c in active for p in c.positions]
            values = torch.cat([c.values for c in active])
            y = lm.logits(x.expand(len(active), -1).contiguous(),
                          [(RESID(layer), edit(rows, pos, values, replace))])[:, -1]
            yield active, y


def token_scores(logits, indices):
    """Логиты и log-probability кандидатов, глобальный top-1 и top-1 среди кандидатов."""
    z = logits[:, indices]
    lp = z - logits.logsumexp(dim=1, keepdim=True)
    return z.cpu().tolist(), lp.cpu().tolist(), logits.argmax(1).cpu().tolist(), z.argmax(1).cpu().tolist()


def value_scores(lm, prefixes, answer):
    """Условные лог-вероятности всех токенов значения и тега закрытия."""
    ids = lm.tensor([prefix + answer[:-1] for prefix in prefixes])
    logp = lm.logits(ids, keep=len(answer)).log_softmax(-1)
    target = lm.tensor(answer)[None, :, None].expand(len(prefixes), -1, -1)
    return logp.gather(2, target).squeeze(-1).cpu().tolist()
