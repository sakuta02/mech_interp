"""Пакетные вмешательства и логиты однотокенных кандидатов."""
from dataclasses import dataclass

import torch

from model import RESID, edit


@dataclass
class Condition:
    name: str
    alpha: float
    positions: tuple
    values: torch.Tensor


def run_edits(lm, layer, jobs, batch):
    for start in range(0, len(jobs), batch):
        chunk = jobs[start:start + batch]
        entries = [job[0] for job in chunk]
        x = lm.tensor([ids for _, ids in chunk])
        rows = [i for i, cond in enumerate(entries) for _ in cond.positions]
        positions = [pos for cond in entries for pos in cond.positions]
        values = torch.cat([cond.values for cond in entries])
        yield start, lm.logits(x, [(RESID(layer), edit(rows, positions, values))])[:, -1]


def token_scores(logits, indices):
    z = logits[:, indices]
    lp = z - logits.logsumexp(dim=1, keepdim=True)
    return z.cpu().tolist(), lp.cpu().tolist(), logits.argmax(1).cpu().tolist(), z.argmax(1).cpu().tolist()
