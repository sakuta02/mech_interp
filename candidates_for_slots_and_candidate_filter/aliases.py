"""Эффект записи канонического города, его алиаса или токенно близкого города."""
import pandas as pd

from data import FAMILIES, alias_cases
from evaluate import value_scores
from prompts import continuation


def run(lm, cfg, out, log):
    rows, originals = [], {}
    variants = sum(1 + sum(value is not None for value in aliases) for aliases in FAMILIES.values())
    progress = log.progress("aliases · пары городов", cfg.ALIAS_TRIPS * variants, every=20)
    for meta, prompts, correct in alias_cases(lm, cfg):
        destination = continuation(lm, meta["family"])
        layover = continuation(lm, meta["layover"])
        group = meta["group"]
        if group not in originals:
            originals[group] = sum(value_scores(lm, [correct.call], destination)[0])
        baseline = originals[group]
        prefixes = [prompts[key].call for key in ("test", "control")]
        dest_scores = value_scores(lm, prefixes, destination)
        via_scores = value_scores(lm, prefixes, layover)
        t, c = map(sum, dest_scores)
        vt, vc = map(sum, via_scores)
        meta["order"] = " ".join(meta["order"])
        rows.append(dict(meta, slot_position=len(prefixes[0]) - 1,
                         test_logp=t, control_logp=c, correct_logp=baseline, delta=t - c,
                         test_minus_correct=t - baseline, control_minus_correct=c - baseline,
                         delta_first=dest_scores[0][0] - dest_scores[1][0],
                         layover_delta=vt - vc, delta_log_odds=(t - vt) - (c - vc),
                         test_per_token=dest_scores[0], control_per_token=dest_scores[1]))
        progress(len(rows))
    pd.DataFrame(rows).to_csv(out / "aliases_raw.csv", index=False)
