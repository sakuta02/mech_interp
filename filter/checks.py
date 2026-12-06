"""Проверки локального сквозного прогона и границ вмешательств."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from interventions import project, same_norm


def check_math(lm):
    h = lm.tensor([[1., 4.], [4., 7.]])
    donor = lm.tensor([[3., 8.], [2., 9.]])
    u = lm.tensor([1., 0.])
    d = donor - h
    shift = project(d, u)
    assert torch.equal((h + shift) @ u, donor @ u)
    assert torch.equal((h + .5 * shift) @ u, .5 * ((h @ u) + (donor @ u)))
    assert torch.equal(project(-d, u), -shift)
    assert torch.equal(shift.norm(dim=-1), same_norm(lm.tensor([0., 1.]), shift).norm(dim=-1))


def check_outputs(cfg, out, layers, log):
    log("[test] проверка сырых таблиц и графиков")
    raw = pd.read_csv(out / "patch_raw.csv")
    base = pd.read_csv(out / "behavior_raw.csv")
    gen = pd.read_csv(out / "generation_raw.csv")
    probes = pd.read_csv(out / "readout_raw.csv")
    head = pd.read_csv(out / "circuit_raw.csv")
    n = cfg.VAL + cfg.IID + cfg.OOD
    assert len(base) == (n + cfg.LATE) * 12
    assert len(gen) == min(cfg.GEN_BLOCKS, cfg.IID) * 12
    assert set(raw.layer) == set(layers) - {0}
    assert set(probes.layer) == set(layers)
    assert set(raw.factor) == {"eligibility", "priority", "gate", "joint", "fallback"}
    regular = len(cfg.ALPHAS) + 4
    expected = (8 * regular + 4 * (len(cfg.ALPHAS) + 4) + 4 * 3 +
                2 * (len(cfg.ALPHAS) + 3)) * n * (len(layers) - int(0 in layers))
    assert len(raw) == expected, (len(raw), expected)
    assert raw["max_norm_ratio"].between(0., 1.0001).all()
    assert np.isfinite(raw[["target_logit", "target_logp", "margin_gain", "step_norm"]]).all().all()
    assert np.isfinite(probes.value).all()
    assert set(head.method) == {"attention", "value", "attention_value", "head_full"}
    assert np.isfinite(head[["score_gap", "base_gap", "gap", "gain", "delta_norm"]]).all().all()
    assert head.probability.between(0., 1.).all()
    assert head.donor_probability.between(0., 1.).all()
    assert (head.groupby(["block", "layer", "head", "group", "chosen_head", "first"]).size() == 4).all()
    assert {"behavior_cross.png", "behavior_backup.png", "readout_iid.png", "patch_crossed.png",
            "gate_iid.png", "circuit.png"} <= {p.name for p in Path(out).glob("*.png")}
    warnings = 0
    for name, value in (("свободный XML разбирается", gen.parsed.mean()),
                        ("точность базового префикса iid", base.query("split == 'iid'").correct.mean())):
        bad = value < .75
        warnings += int(bad)
        log(f"[test] {'WARN' if bad else 'OK'} {name}: {value:.1%}")
    log(f"[test] итог: провалено 0, предупреждений {warnings}")
