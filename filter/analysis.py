"""Блочный бутстреп и сводки по условиям."""
import numpy as np
import pandas as pd


def summary(frame, keys, metrics, cfg, out):
    rng = np.random.default_rng(cfg.SEED + 30)
    by_block = frame.groupby([*keys, "block"], dropna=False)[metrics].mean().reset_index()
    result = []
    for labels, group in by_block.groupby(keys, dropna=False):
        values = group[metrics].to_numpy(dtype=float)
        sampled = values[rng.integers(len(values), size=(cfg.BOOT, len(values)))].mean(axis=1)
        limits = np.percentile(sampled, (2.5, 97.5), axis=0)
        row = dict(zip(keys, labels if isinstance(labels, tuple) else (labels,)))
        row["n_blocks"] = len(values)
        for k, metric in enumerate(metrics):
            row.update({metric: values[:, k].mean(), f"{metric}_lo": limits[0, k], f"{metric}_hi": limits[1, k]})
        result.append(row)
    result = pd.DataFrame(result)
    result.to_csv(out, index=False)
    return result


def describe(cfg, out, baseline, generation, read, patch, circuit):
    behavior = summary(baseline, ["split", "family", "first", "rank"],
                       ["correct", "correct_restricted", "eligible_order_strict", "all_eligible_above"],
                       cfg, out / "behavior_summary.csv")
    gen = summary(generation, ["split", "family", "first", "rank"], ["correct", "parsed"],
                  cfg, out / "generation_summary.csv")
    probes = summary(read, ["split", "family", "layer", "method", "metric"], ["value"],
                     cfg, out / "readout_summary.csv")
    patches = summary(patch, ["split", "factor", "layer", "method", "alpha", "target_eligible"],
                      ["correct", "correct_restricted", "margin_gain", "target_gain", "reference_gain"],
                      cfg, out / "patch_summary.csv")
    valid = patch.query("recipient_correct and donor_correct")
    if len(valid):
        summary(valid, ["split", "factor", "layer", "method", "alpha", "target_eligible"],
                ["correct", "correct_restricted", "margin_gain", "target_gain", "reference_gain"],
                cfg, out / "patch_summary_endpoints_correct.csv")
    gate = patch.query("factor == 'gate'").pivot(
        index=["split", "block", "layer", "method", "alpha", "rank"],
        columns="target_eligible", values="reference_gain").reset_index()
    orientation = 1 - 2 * gate["rank"]
    gate["eligible_gain"] = gate[True] * orientation
    gate["ineligible_gain"] = gate[False] * orientation
    gate["interaction"] = gate.eligible_gain - gate.ineligible_gain
    gate.to_csv(out / "gate_pairs.csv", index=False)
    gating = summary(gate, ["split", "layer", "method", "alpha", "rank"],
                     ["eligible_gain", "ineligible_gain", "interaction"], cfg, out / "gate_summary.csv")
    heads = summary(circuit, ["split", "group", "method", "first"], ["oriented_gain", "candidate_top"],
                    cfg, out / "circuit_summary.csv")
    return behavior, gen, probes, patches, gating, heads
