"""Сводки и доверительные интервалы с ресемплингом целых блоков."""
import numpy as np
import pandas as pd


def summary(rows, keys, metrics, seed, boot):
    rng = np.random.default_rng(seed)
    result = []
    for key, cell in rows.groupby(keys, sort=True):
        blocks = cell.groupby("group")[metrics].mean().to_numpy()
        n = len(blocks)
        draw = blocks[rng.integers(n, size=(boot, n))].mean(axis=1)
        low, high = np.quantile(draw, (0.025, 0.975), axis=0)
        row = dict(zip(keys, key), n=len(cell), n_blocks=n)
        for name, mean, lo, hi in zip(metrics, blocks.mean(axis=0), low, high):
            row.update({name: mean, f"{name}_lo": lo, f"{name}_hi": hi})
        result.append(row)
    return pd.DataFrame(result)


def describe_pool(out, cfg, log):
    rows = pd.read_csv(out / "pool_raw.csv")
    metrics = [f"{m}_{k}" for m in ("gain", "top", "margin_shift")
               for k in ("backup_other", "backup_target", "chosen_target")] + ["top_other_token"]
    keys = ["split", "condition", "alpha", "layer"]
    result = summary(rows, keys, metrics, cfg.SEED, cfg.BOOT)
    result.to_csv(out / "pool_summary.csv", index=False)
    correct = summary(rows[rows.base_ok], keys, metrics, cfg.SEED, cfg.BOOT)
    correct.to_csv(out / "pool_summary_base_ok.csv", index=False)
    base = rows[rows.condition == "base"]
    behavior = base.groupby("split").base_ok.agg(["sum", "count", "mean"])
    behavior.to_csv(out / "pool_baseline.csv")
    log("pool: top-1 правильного кандидата без вмешательства", behavior["mean"].round(3).to_dict())
    index = ["split", "group", "rotation", "alpha", "layer"]
    p = rows[rows.condition.isin(("pool", "filter", "sum", "filter_norm_sum"))]
    p = p.pivot(index=index, columns="condition", values="gain_backup_other").reset_index()
    p["interaction"] = p["sum"] - p["pool"] - p["filter"]
    p["sum_minus_norm_filter"] = p["sum"] - p["filter_norm_sum"]
    interaction = p.dropna(subset=["interaction"])
    cols = ["split", "alpha", "layer"]
    inter = summary(interaction, cols, ["interaction"], cfg.SEED, cfg.BOOT)
    matched = summary(p.dropna(subset=["sum_minus_norm_filter"]), cols,
                      ["sum_minus_norm_filter"], cfg.SEED, cfg.BOOT)
    inter = inter.merge(matched, on=cols, how="left", suffixes=("", "_matched"))
    inter.to_csv(out / "pool_interaction.csv", index=False)
    readout = pd.read_csv(out / "pool_readout.csv")
    metrics = ["pool", "filter", "pool_chosen", "filter_other"]
    for m in metrics:
        readout[m] = (readout[m] > 0).astype(float) + 0.5 * (readout[m] == 0)
    read = summary(readout, ["split", "layer"], metrics, cfg.SEED, cfg.BOOT)
    read.to_csv(out / "pool_readout_summary.csv", index=False)
    return result, inter, read


def describe_aliases(out, cfg):
    rows = pd.read_csv(out / "aliases_raw.csv")
    table = summary(rows, ["family", "kind", "written", "n_tokens", "overlap"],
                    ["delta", "delta_first", "layover_delta", "delta_log_odds",
                     "test_minus_correct", "control_minus_correct"], cfg.SEED, cfg.BOOT)
    table.to_csv(out / "aliases_summary.csv", index=False)
    return table


def describe_used(out, cfg, log):
    rows = pd.read_csv(out / "used_raw.csv")
    base = rows[rows.condition == "base"].copy()
    base["p_destination"] = np.exp(base.logp_destination)
    base.to_csv(out / "used_baseline.csv", index=False)
    behavior = summary(base, ["history"], ["p_destination", "top_destination"], cfg.SEED, cfg.BOOT)
    behavior.to_csv(out / "used_baseline_summary.csv", index=False)
    paired = base[base.history.isin(("used", "unused"))].pivot(
        index=["group", "destination"], columns="history", values=["logp_destination", "margin"])
    paired["gap_logp"] = paired["logp_destination"]["used"] - paired["logp_destination"]["unused"]
    paired["gap_margin"] = paired["margin"]["used"] - paired["margin"]["unused"]
    gaps = paired[["gap_logp", "gap_margin"]].droplevel(1, axis=1).reset_index()
    gaps["comparison"] = "used_minus_unused"
    gap = summary(gaps, ["comparison"], ["gap_logp", "gap_margin"], cfg.SEED, cfg.BOOT)
    gap.to_csv(out / "used_baseline_gap.csv", index=False)
    log("used: средняя разница базового log P (used − unused)", round(gap.gap_logp.iloc[0], 3))
    effects = summary(rows, ["history", "condition", "alpha", "layer"],
                      ["gain_destination", "margin_shift", "top_destination", "top_layover", "top_other_token"],
                      cfg.SEED, cfg.BOOT)
    effects.to_csv(out / "used_summary.csv", index=False)
    readout = pd.read_csv(out / "used_readout.csv")
    readout["accuracy"] = (readout.projection > 0).astype(float) + 0.5 * (readout.projection == 0)
    read = summary(readout, ["layer"], ["accuracy", "projection", "vector_norm"], cfg.SEED, cfg.BOOT)
    read.to_csv(out / "used_readout_summary.csv", index=False)
    return effects, read, behavior
