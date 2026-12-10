"""Кандидаты на слот и фильтрация уже записанных значений в MiniCPM."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import time

import torch

import aliases, analysis, checks, plots, pool, used
from config import Config
from data import pool_groups, used_groups, word_splits
from model import LM
from utils import Logger, set_seed


HERE = Path(__file__).resolve().parent


def options():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="локальный сквозной тест")
    mode.add_argument("--run", action="store_true", help="полный прогон")
    ap.add_argument("--modules", help="через запятую: pool, aliases, used")
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"))
    ap.add_argument("--model", help="имя модели или локальная папка")
    ap.add_argument("--out", type=Path, help="пустая папка для результатов")
    args = ap.parse_args()
    cfg = Config.test() if args.test else Config()
    modules = tuple(x.strip() for x in args.modules.split(",")) if args.modules else cfg.MODULES
    if set(modules) - set(cfg.MODULES) or len(set(modules)) != len(modules):
        ap.error("--modules: укажите разные модули из pool,aliases,used")
    cfg = replace(cfg, MODULES=modules, DEVICE=args.device or cfg.DEVICE, MODEL=args.model or cfg.MODEL)
    mode = "test" if args.test else "run"
    out = args.out.resolve() if args.out else HERE / "results" / f"{mode}_{time.strftime('%Y%m%d-%H%M%S')}"
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        ap.error(f"Папка результатов должна быть пустой: {out}")
    return cfg, out, args.test


def main():
    cfg, out, test = options()
    log = Logger(out)
    log(f"{'test' if test else 'run'}, модули: {', '.join(cfg.MODULES)}, результаты: {out}")
    set_seed(cfg.SEED)
    torch.set_grad_enabled(False)
    lm = LM(cfg, log)
    layers = tuple(l for l in cfg.LAYERS if l < lm.n_layers) if cfg.LAYERS else tuple(range(lm.n_layers))
    cfg = replace(cfg, GEN_LAYER=min(cfg.GEN_LAYER, lm.n_layers - 1))
    words, cities = word_splits(lm, cfg.SEED)
    metadata = dict(config=asdict(cfg), layers=layers, device=lm.device, words=words, cities=cities)
    (out / "config.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    ck = checks.Checker(log) if test else None
    if ck:
        if "pool" in cfg.MODULES:
            first = next(pool_groups(lm, cfg, words))[0].prompt.call
        else:
            first = next(used_groups(lm, cfg, cities))[0].prompts["correct"].call
        checks.check_hooks(ck, lm, first)
        checks.check_math(ck, lm)
    if "pool" in cfg.MODULES:
        pool.run(lm, cfg, words, layers, out, log)
        log("pool · сводки и графики")
        plots.pool(out, cfg, *analysis.describe_pool(out, cfg, log))
    if "aliases" in cfg.MODULES:
        aliases.run(lm, cfg, out, log)
        log("aliases · сводки и графики")
        plots.aliases(out, analysis.describe_aliases(out, cfg))
    if "used" in cfg.MODULES:
        used.run(lm, cfg, cities, layers, out, log)
        log("used · сводки и графики")
        plots.used(out, cfg, *analysis.describe_used(out, cfg, log))
    if ck:
        checks.check_outputs(ck, cfg, out, layers)
    log("готово")
    ok = ck.report() if ck else True
    print(shutil.make_archive(str(out), "zip", out), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
