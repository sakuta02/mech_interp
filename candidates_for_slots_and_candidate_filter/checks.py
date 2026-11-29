class Checker:
    """Собирает результаты проверок: провалы (FAIL) и предупреждения (WARN)."""
    def __init__(self, log):
        """Запоминает лог и заводит списки провалов и предупреждений."""
        self.log, self.failed, self.warned = log, [], []

    def __call__(self, name, cond, detail=""):
        """Записывает результат проверки; ложное условие считается провалом."""
        self.log(f"[test] {'OK  ' if cond else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
        if not cond:
            self.failed.append(name)

    def warn(self, name, cond, detail=""):
        """То же, но ложное условие даёт только предупреждение."""
        self.log(f"[test] {'OK  ' if cond else 'WARN'} {name}" + (f"  ({detail})" if detail else ""))
        if not cond:
            self.warned.append(name)

    def report(self):
        """Печатает итог; True, если провалов нет."""
        self.log(f"[test] итог: провалено {len(self.failed)}, предупреждений {len(self.warned)}"
                 + (f"; провалены: {self.failed}" if self.failed else ""))
        return not self.failed


def check_hooks(ck, lm, ids):
    """Сверяет с базой читающий хук и тождественную подмену слота."""
    import torch
    from model import RESID, edit

    x = lm.tensor([ids])
    base = lm.logits(x)
    h, read = lm.states(ids, [-1], with_logits=True)
    layer = min(24, lm.n_layers - 1)
    rep = lm.logits(x, [(RESID(layer), edit([0], [-1], h[layer], replace=True))])
    ck("читающий хук сохраняет логиты", torch.equal(base[0, -1], read))
    ck("тождественный патч сохраняет логиты", torch.equal(base, rep))
    ck("все слои записали конечные состояния", torch.isfinite(h).all().item()
       and (h.norm(dim=-1) > 0).all().item())


def check_math(ck, lm):
    """Проверяет контрасты, нормы и оба типа индексированной правки."""
    import torch
    from model import edit
    from pool import contrasts
    from vectors import fit, match_norm

    sites = lm.tensor([[[1., 0.], [2., 0.], [4., 0.], [8., 0.]]])
    d = contrasts(sites)
    ck("P + F совпадает с разностью крайних групп", torch.equal(d[0] + d[1], sites[:, 3] - sites[:, 0]))
    real, shuffled = fit([d] * 4, lm.device, 1)
    ck("перемешивание сбалансировано", torch.equal(real, d) and not shuffled.any().item())
    ctrl = match_norm(lm.tensor([0., 2.]), lm.tensor([3., 0.]))
    ck("контроль той же нормы", torch.equal(ctrl, lm.tensor([0., 3.])))
    act = torch.zeros(2, 3, 2, device=lm.device)
    edit([0, 1], [1, -1], lm.tensor([[1., 2.], [3., 4.]]))(act, None)
    ck("пакетная правка меняет только нужные позиции", act.sum().item() == 10 and act[1, -1, 1].item() == 4
       and act[0, 1, 1].item() == 2 and act[:, 0].sum().item() == 0)


def check_outputs(ck, cfg, out, layers):
    """Проверяет парность, полноту и конечность чисел сквозного прогона."""
    import numpy as np
    import pandas as pd

    n_layers = sum(l != 0 for l in layers)
    if "pool" in cfg.MODULES:
        p = pd.read_csv(out / "pool_raw.csv")
        n = 4 * (cfg.POOL_TEST + 2 * cfg.POOL_TRANSFER)
        ck("pool: все строки и условия", len(p) == n * (1 + n_layers * (5 * len(cfg.ALPHAS) + 10)))
        ck("pool: конечные логиты и сдвиги", np.isfinite(p.filter(regex="^(logit|logp|gain)_")).all().all())
        read = pd.read_csv(out / "pool_readout.csv")
        ck("pool: слой 0 дает нулевой сигнал после контрбалансировки fit",
           np.abs(read.loc[read.layer == 0, ["pool", "filter"]]).lt(1e-5).all().all())
        gen = pd.read_csv(out / "pool_generation.csv")
        ck("pool: пройдены все варианты генерации", len(gen) == 6 * min(cfg.GEN_EXAMPLES, cfg.POOL_TEST))
        ck.warn("pool: базовый вызов с тегами разобран", gen.query("condition == 'base'").value.notna().all())
        ck.warn("pool: базовый top-1 на iid ≥75%", p.query("condition == 'base' and split == 'iid'").base_ok.mean() >= .75)
        ck("pool: записаны графики", (out / "pool_iid_steering.png").is_file())
    if "aliases" in cfg.MODULES:
        a = pd.read_csv(out / "aliases_raw.csv")
        ck("aliases: все пары и конечные лог-вероятности", len(a) == 17 * cfg.ALIAS_TRIPS
           and np.isfinite(a[["test_logp", "control_logp", "correct_logp", "delta_log_odds"]]).all().all())
        ny = a[a.family == "New York"].drop_duplicates("kind").set_index("kind")
        ck("aliases: exact и extended перекрываются на двух токенах", ny.at["exact", "overlap"] == 2
           and ny.at["extended", "overlap"] == 2)
        ck("aliases: NYC, York и настоящий токенный overlap разведены", ny.at["alias", "overlap"] == 0
           and ny.at["surface_overlap", "overlap"] == 0 and ny.at["overlap", "overlap"] > 0)
        ck("aliases: записаны графики", (out / "aliases_new_york.png").is_file())
    if "used" in cfg.MODULES:
        u = pd.read_csv(out / "used_raw.csv")
        ck("used: все истории и условия", len(u) == 2 * cfg.USED_TEST * (3 + 2 * n_layers * (len(cfg.ALPHAS) + 4)))
        ck("used: правка только в историях с неверным origin", not u.query("history == 'correct'").layer.ge(0).any())
        ck("used: конечные лог-вероятности и сдвиги", np.isfinite(u[["logp_destination", "margin_shift"]]).all().all())
        ck.warn("used: правильный контекст даёт destination ≥75%",
                u.query("history == 'correct'").correct_context_ok.mean() >= .75)
        ck("used: записаны графики", (out / "used_steering.png").is_file())
