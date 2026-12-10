"""Раздельные графики для поведения, проб, вмешательств и цепи внимания."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


BLUE, RED, GREEN, GREY = "#2766a1", "#b44835", "#277b69", "#777777"


def save(fig, out, name, shared_legend=False):
    fig.tight_layout(rect=(0, .13, 1, 1) if shared_legend else None)
    fig.savefig(out / f"{name}.png", dpi=170)
    plt.close(fig)


def curve(ax, data, metric, label, color, x="layer", dashed=False):
    if data.empty:
        return
    data = data.sort_values(x)
    ax.plot(data[x], data[metric], color=color, label=label, ls="--" if dashed else "-",
            marker="o" if len(data) < 6 else None, markersize=3)
    ax.fill_between(data[x], data[f"{metric}_lo"], data[f"{metric}_hi"], color=color, alpha=.12)


def axis(ax, ylabel, xlabel="Слой", legend=True):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    if xlabel == "Слой":
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8)


def groups(ax, frame, metric, label, categories, x, offset, color):
    frame = frame.set_index("label").reindex(categories)
    values = frame[metric].to_numpy(float)
    err = np.maximum(0, np.stack((values - frame[f"{metric}_lo"], frame[f"{metric}_hi"] - values)))
    ax.bar(x + offset, values, .32, yerr=err if np.isfinite(err).any() else None,
           label=label, color=color, capsize=2, error_kw={"alpha": .55})


def plot(out, behavior, gen, probes, patches, gate, heads):
    for family, title in (("cross", "Пригодность × приоритет"), ("backup", "Исключение фаворита")):
        fig, ax = plt.subplots(figsize=(7, 3.8))
        labels = ["0, 0", "0, 1", "1, 0", "1, 1"]
        x = np.arange(4)
        for df, label, offset, color in ((behavior, "Заданный префикс", -.17, BLUE),
                                          (gen, "Свободный вызов", .17, GREEN)):
            d = df.query("family == @family and split == 'iid'").copy()
            d["label"] = d["first"].astype(str) + ", " + d["rank"].astype(str)
            groups(ax, d, "correct", label, labels, x, offset, color)
        ax.set(xticks=x, xticklabels=labels, ylim=(0, 1.08), title=title)
        axis(ax, "Доля верных значений", "Условие и вариант приоритета")
        save(fig, out, f"behavior_{family}")

    for split in ("iid", "ood", "late"):
        selection = probes.query("split == @split")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, family, metric, methods, title in (
            (axes[0], "cross", "eligibility_pairwise", (
                ("eligibility_direction", "Токен названия", BLUE, False),
                ("slot_eligibility", "Слот", GREEN, False),
                ("eligibility_direction_shuffle", "Перемешанные метки", GREY, True)), "Кто подходит"),
            (axes[1], "backup", "backups_both", (
                ("name_rank", "Токен названия", BLUE, False),
                ("slot_rank", "Слот", GREEN, False),
                ("logit", "Выходные логиты", RED, True),
                ("slot_rank_shuffle", "Перемешанные метки", GREY, True)), "Порядок обоих запасных"),
        ):
            for method, label, color, dashed in methods:
                curve(ax, selection.query("family == @family and metric == @metric and method == @method"),
                      "value", label, color, dashed=dashed)
            ax.set(ylim=(0, 1.04), title=title)
            axis(ax, "Доля верных сравнений" if ax == axes[0] else "Доля верных блоков")
        save(fig, out, f"readout_{split}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, factor, title in ((axes[0], "eligibility", "Перенос пригодности"), (axes[1], "priority", "Перенос приоритета")):
        d = patches.query("split == 'iid' and factor == @factor and alpha == 1")
        for method, label, color, dashed in (
            ("project", "Проекция", BLUE, False), ("full_pure", "Полная подстановка одного фактора", GREEN, True),
            ("random", "Случайное направление", GREY, True), ("shuffle", "Перемешанные метки", RED, True),
        ):
            curve(ax, d.query("method == @method"), "margin_gain", label, color, dashed=dashed)
        ax.axhline(0, color="black", lw=.65)
        ax.set_title(title)
        axis(ax, "Сдвиг запаса логитов", legend=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=4, frameon=False, fontsize=8)
    save(fig, out, "patch_crossed", shared_legend=True)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, factor, title in ((axes[0], "eligibility", "Пригодность"), (axes[1], "priority", "Приоритет")):
        val = patches.query("split == 'val' and factor == @factor and method == 'project' and alpha == 1")
        layer = int(val.loc[val.margin_gain.idxmax(), "layer"])
        for split, label, color in (("iid", "Новые имена", BLUE), ("ood", "Новая формулировка", GREEN)):
            d = patches.query(
                "split == @split and factor == @factor and layer == @layer and method in ['base', 'project']")
            curve(ax, d, "margin_gain", label, color, x="alpha")
        ax.axhline(0, color="black", lw=.65)
        ax.set_title(f"{title}, слой {layer}")
        axis(ax, "Сдвиг запаса логитов", "Доля естественного сдвига")
    save(fig, out, "patch_dose")

    for split in ("iid", "ood"):
        fig, ax = plt.subplots(figsize=(7, 3.9))
        d = gate.query("split == @split and method == 'matched' and rank == 0")
        curve(ax, d, "eligible_gain", "Кандидат подходит", BLUE)
        curve(ax, d, "ineligible_gain", "Кандидат не подходит", RED)
        ax.axhline(0, color="black", lw=.65)
        axis(ax, "Сдвиг разницы логитов при повышении приоритета")
        save(fig, out, f"gate_{split}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    methods = ["attention", "value", "attention_value", "head_full"]
    names = ["Вес", "V", "Вес и V", "Голова"]
    x = np.arange(4)
    for first, ax in enumerate(axes):
        d = heads.query("split == 'iid' and first == @first").rename(columns={"method": "label"})
        for group, label, offset, color in (("selected", "Выбранные головы", -.17, BLUE),
                                             ("control", "Контрольные головы", .17, GREY)):
            groups(ax, d.query("group == @group"), "oriented_gain", label, methods, x, offset, color)
        ax.axhline(0, color="black", lw=.65)
        ax.set(xticks=x, xticklabels=names,
               title="Неподходящий → подходящий" if first == 0 else "Подходящий → неподходящий")
        axis(ax, "Сдвиг в сторону донора", "Что подменили")
    save(fig, out, "circuit")
