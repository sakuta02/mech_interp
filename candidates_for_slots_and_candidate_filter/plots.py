"""Отдельные графики для контрастов, контролей и переноса."""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = ("#0072B2", "#D55E00", "#009E73", "#6F4B99", "#8B6511")
NULL = "#686868"
NAMES = {
    "pool": "Пул", "filter": "Выбор", "sum": "Пул + выбор",
    "filter_norm_sum": "Выбор, норма суммы", "pool_chosen": "Пул среди отмеченных",
    "filter_other": "Выбор среди чужих", "random_pool": "Случайный, норма пула",
    "random_filter": "Случайный, норма выбора", "random_sum": "Случайный, норма суммы",
    "shuffle_sum": "Переставлены метки", "minus_sum": "Обратный знак суммы",
    "remove_pool": "Убрать пул у цели", "remove_filter": "Убрать выбор у цели",
    "random_remove_pool": "Случайное вычитание", "swap_filter": "Перенести выбор",
    "add_filter_backup": "Добавить выбор запасному", "random_swap": "Случайный перенос",
    "steer": "Стиринг", "random": "Случайный", "shuffled": "Переставлены метки",
    "reverse": "Обратный знак", "patch": "Полный патч слота",
}
SPLITS = {"iid": "Салон, новые названия", "wording": "Салон, другая формулировка",
          "tool": "Другой инструмент, ресторан"}


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def axis(ax, label, zero=0):
    ax.set(xlabel="Слой", ylabel=label)
    ax.axhline(zero, color=NULL, lw=.9, ls=":", zorder=0)
    ax.grid(axis="y", color="#e4e4e4", lw=.7)


def line(ax, rows, metric, label, color, interval=True, style="-"):
    rows = rows.sort_values("layer")
    if rows.empty:
        return
    x, y = rows.layer.to_numpy(), rows[metric].to_numpy()
    ax.plot(x, y, color=color, label=label, lw=1.8, ls=style, marker="." if len(x) <= 5 else None)
    if interval:
        ax.fill_between(x, rows[f"{metric}_lo"], rows[f"{metric}_hi"], color=color, alpha=.12, lw=0)


def steering_lines(ax, data, metric, names, alpha, baseline=0):
    axis(ax, metric[1], baseline)
    for i, name in enumerate(names):
        a = 0 if name == "patch" else alpha
        line(ax, data[(data.condition == name) & (data.alpha == a)], metric[0],
             NAMES[name], COLORS[i], style="--" if name in ("filter_norm_sum", "reverse") else "-")
    ax.legend(frameon=False, fontsize=9)


def pool(out, cfg, table, interactions, readout):
    a = cfg.CTRL_ALPHA
    for split, title in SPLITS.items():
        r = readout[readout.split == split]
        t = table[table.split == split]
        if r.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
        for ax, keys, contrast_title in zip(axes, (("pool", "pool_chosen"), ("filter", "filter_other")),
                                            ("Подходящий тип", "Отметка выбора")):
            axis(ax, "Доля верно упорядоченных пар", .5)
            ax.set(title=contrast_title, ylim=(0, 1.04))
            for i, name in enumerate(keys):
                line(ax, r, name, NAMES[name], COLORS[i])
            ax.legend(frameon=False, fontsize=9)
        fig.suptitle(title)
        save(fig, out, f"pool_{split}_readout")

        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        steering_lines(ax, t, ("gain_backup_other", "Изменение log P чужого объекта"),
                       ("pool", "filter", "sum", "filter_norm_sum"), a)
        ax.set_title(f"{title} · добавки к чужому объекту (α = {a:g})")
        save(fig, out, f"pool_{split}_steering")

        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        base = t.loc[t.condition == "base", "top_backup_other"].iloc[0]
        steering_lines(ax, t, ("top_backup_other", "Доля top-1 чужого объекта"),
                       ("pool", "filter", "sum", "filter_norm_sum"), a, base)
        ax.set(title=title, ylim=(0, 1.03))
        save(fig, out, f"pool_{split}_top1")

        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        axis(ax, "Разница эффектов в log P")
        s = interactions[(interactions.split == split) & (interactions.alpha == a)]
        line(ax, s, "interaction", "Сумма минус отдельные эффекты", COLORS[0])
        line(ax, s, "sum_minus_norm_filter", "Сумма минус выбор той же нормы", COLORS[1])
        ax.set_title(f"{title} · совместный эффект (α = {a:g})")
        ax.legend(frameon=False, fontsize=9)
        save(fig, out, f"pool_{split}_interaction")

    iid = table[table.split == "iid"]
    controls = (
        ("controls", ("gain_backup_other", "Изменение log P чужого объекта"),
         ("sum", "random_sum", "shuffle_sum", "minus_sum"), "Контроли для суммы"),
        ("single_controls", ("gain_backup_other", "Изменение log P чужого объекта"),
         ("pool", "random_pool", "filter", "random_filter"), "Контроли для отдельных векторов"),
        ("removal", ("gain_chosen_target", "Изменение log P выбранного объекта"),
         ("remove_pool", "random_remove_pool"), "Вычитание направления пула у цели"),
        ("swap", ("gain_backup_target", "Изменение log P запасного объекта"),
         ("swap_filter", "remove_filter", "add_filter_backup", "random_swap"), "Перенос выбора на запасного"),
    )
    for name, metric, series, title in controls:
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        steering_lines(ax, iid, metric, series, a)
        ax.set_title(f"{title} (α = {a:g})")
        save(fig, out, f"pool_{name}")

    g = pd.read_csv(out / "pool_geometry.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axis(axes[0], "Норма вектора")
    axis(axes[1], "Косинус между векторами")
    for i, (metric, name) in enumerate((("norm_pool", "Пул"), ("norm_filter", "Выбор"), ("norm_sum", "Сумма"))):
        line(axes[0], g, metric, name, COLORS[i], interval=False)
    for i, (metric, name) in enumerate((
            ("cosine_pool_filter", "Пул и выбор"),
            ("cosine_pool_across_choice", "Пул у запасных и отмеченных"),
            ("cosine_filter_across_type", "Выбор у своих и чужих"))):
        line(axes[1], g[g.layer > 0], metric, name, COLORS[i], interval=False)
    axes[1].set_ylim(-1.05, 1.05)
    for ax in axes:
        ax.legend(frameon=False, fontsize=9)
    save(fig, out, "pool_geometry")

    gen = pd.read_csv(out / "pool_generation.csv")
    if not gen.empty:
        rates = pd.crosstab(gen.condition, gen.outcome, normalize="index")
        order = ["free", "base", "pool", "filter", "sum", "filter_norm_sum"]
        outcomes = {"chosen_target": "Верный объект", "backup_other": "Чужой объект под правкой",
                    "backup_target": "Запасной своего типа", "chosen_other": "Другой чужой объект",
                    "other": "Иное значение", "unparsed": "Нет разобранного значения"}
        rates = rates.reindex(index=order, columns=list(outcomes), fill_value=0)
        rates = rates.rename(index={"free": "Свободный вызов", "base": "Базовый префикс", **NAMES})
        rates.rename(columns=outcomes).to_csv(out / "pool_generation_summary.csv")
        fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
        rates.rename(columns=outcomes).plot.barh(stacked=True, color=(*COLORS, NULL), ax=ax)
        ax.invert_yaxis()
        ax.set(xlabel="Доля разобранных исходов и ошибок формата", ylabel="", xlim=(0, 1),
               title=f"Генерация значения · слой {cfg.GEN_LAYER}, α = {a:g}")
        ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        save(fig, out, "pool_generation")


def aliases(out, table):
    order = {"exact": "Точное совпадение", "alias": "Алиас", "extended": "Расширенная запись",
             "overlap": "Другой город", "surface_overlap": "Совпадение по буквам"}
    for family, cell in table.groupby("family"):
        cell = cell.set_index("kind").reindex([key for key in order if key in set(cell.kind)])
        fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
        y = np.arange(len(cell))
        ax.hlines(y, cell.delta_lo, cell.delta_hi, color=COLORS[0], lw=2)
        ax.scatter(cell.delta, y, color=COLORS[0], zorder=3)
        ax.axvline(0, color=NULL, lw=.9, ls=":")
        ax.set_yticks(y, [f"{word} · {order[k].lower()} · общих токенов {v}" for k, word, v in zip(cell.index, cell.written, cell.overlap)])
        ax.invert_yaxis()
        ax.set(title=family, xlabel="Разность log P города · запись минус равнодлинный контроль")
        save(fig, out, f"aliases_{family.lower().replace(' ', '_')}")


def used(out, cfg, effects, readout, behavior):
    labels = {"correct": "Верный origin", "unused": "Записан layover", "used": "Записан destination"}
    base = behavior.set_index("history").loc[list(labels)]
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    y = np.arange(len(base))
    ax.hlines(y, base.p_destination_lo, base.p_destination_hi, lw=2, color=COLORS[0])
    ax.scatter(base.p_destination, y, color=COLORS[0], zorder=3)
    ax.set_yticks(y, list(labels.values()))
    ax.invert_yaxis()
    ax.set(xlabel="Вероятность токена destination", xlim=(0, 1), title="Выбор города без вмешательства")
    save(fig, out, "used_baseline")


    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    axis(ax, "Доля верно упорядоченных пар", .5)
    line(ax, readout, "accuracy", "Парное чтение по направлению", COLORS[0])
    ax.set(title="Можно ли отличить историю с уже записанным destination?", ylim=(0, 1.04))
    save(fig, out, "used_readout")

    for kind, names in (
            ("steering", ("steer", "random", "shuffled", "reverse")),
            ("patch", ("steer", "patch"))):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
        for ax, h, label in zip(axes, ("unused", "used"), ("Записан layover · прибавляем",
                                                           "Записан destination · вычитаем")):
            res = effects[(effects.history == h) & (effects.layer > 0)]
            steering_lines(ax, res, ("gain_destination", "Изменение log P destination"),
                           names, cfg.CTRL_ALPHA)
            ax.set_title(label)
        fig.suptitle(f"Правка перед значением destination · α = {cfg.CTRL_ALPHA:g}")
        save(fig, out, f"used_{kind}")
