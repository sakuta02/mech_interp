"""Пригодность и приоритет кандидатов при заполнении слота MiniCPM."""
import argparse
from contextlib import ExitStack
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import time

import pandas as pd
import torch

import analysis
import behavior
import checks
import circuit
import interventions
import plots
import readout
from config import Config
from data import blocks, split_names
from model import LM
from utils import Logger, set_seed


HERE = Path(__file__).resolve().parent


def options():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="локальный сквозной тест")
    mode.add_argument("--run", action="store_true", help="полный прогон")
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"))
    ap.add_argument("--model", help="название модели или локальная папка")
    ap.add_argument("--out", type=Path, help="пустая папка для результатов")
    args = ap.parse_args()
    cfg = Config.test() if args.test else Config()
    cfg = replace(cfg, DEVICE=args.device or cfg.DEVICE, MODEL=args.model or cfg.MODEL)
    label = "test" if args.test else "run"
    out = args.out.resolve() if args.out else HERE / "results" / f"{label}_{time.strftime('%Y%m%d-%H%M%S')}"
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        ap.error(f"Папка результатов должна быть пустой: {out}")
    return cfg, out, args.test


def writer(files, out, filename):
    handle = files.enter_context((out / filename).open("w", newline="", encoding="utf-8"))
    csv_writer = None

    def append(rows):
        nonlocal csv_writer
        for row in rows:
            if csv_writer is None:
                csv_writer = csv.DictWriter(handle, fieldnames=row)
                csv_writer.writeheader()
            csv_writer.writerow(row)
        handle.flush()

    return append


def describe_examples(dataset, out):
    with (out / "examples.jsonl").open("w", encoding="utf-8") as file:
        for block in dataset:
            for key, example in block.examples.items():
                row = dict(**behavior.meta(block, key), names=block.names, roles=block.roles,
                           eligible=example.eligible, priority=example.priority,
                           positions=example.positions, candidate_ids=block.token_ids,
                           n_tokens=len(example.call), user=example.user, expected=block.names[example.winner])
                file.write(json.dumps(row, ensure_ascii=False) + "\n")


def fit_probes(lm, cfg, dataset, layers, out, log):
    train = [b for b in dataset if b.split == "fit"]
    progress = log.progress("активации fit", len(train), 8)
    captures = []
    for i, block in enumerate(train):
        captures.append((block, readout.observe(lm, block, layers)))
        progress(i + 1)
    p = readout.fit(captures, layers, cfg, log)
    tensors = {l: {k: torch.from_numpy(v) for k, v in params.items()} for l, params in p.items()}
    torch.save(tensors, out / "directions_and_probes.pt")
    return p


def collect(lm, cfg, dataset, layers, parameters, out, log, test):
    holdout = [b for b in dataset if b.split != "fit"]
    progress = log.progress("поведение, пробы и парные правки", len(holdout), 2)
    prepared = interventions.prepare(parameters, lm, cfg.SEED + 3)
    generated = dict.fromkeys(("cross", "gate", "backup"), 0)
    with ExitStack() as files:
        base_out = writer(files, out, "behavior_raw.csv")
        gen_out = writer(files, out, "generation_raw.csv")
        p_out = writer(files, out, "readout_raw.csv")
        patch_out = writer(files, out, "patch_raw.csv")
        for i, block in enumerate(holdout):
            obs = readout.observe(lm, block, layers)
            if test and block.split == "late" and block.family != "backup":
                assert torch.equal(obs.h[:, :2, :4], obs.h[:, 2:, :4])
            base_out(behavior.base_rows(block, obs))
            p_out(readout.read_rows(block, obs, parameters))
            if block.split == "iid" and generated[block.family] < cfg.GEN_BLOCKS:
                gen_out(behavior.generate(lm, block, cfg))
                generated[block.family] += 1
            if block.split != "late":
                patch_out(interventions.run(lm, block, obs, prepared, cfg))
            progress(i + 1, block.id)


def main():
    cfg, out, test = options()
    log = Logger(out)
    log(f"{'test' if test else 'run'} · filter · {out}")
    set_seed(cfg.SEED)
    torch.set_grad_enabled(False)
    lm = LM(cfg, log)
    layers = tuple(range(lm.n_layers)) if cfg.LAYERS is None else tuple(
        sorted({min(x, lm.n_layers - 1) for x in cfg.LAYERS}))
    if not any(layers):
        raise ValueError("Для вмешательств нужен хотя бы один слой после слоя 0")
    banks = split_names(lm, cfg.SEED)
    dataset = list(blocks(lm, cfg, banks))
    metadata = dict(config=asdict(cfg), layers=layers, device=lm.device, name_pools=banks)
    (out / "config.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    describe_examples(dataset, out)
    log(f"данные выровнены · блоков {len(dataset)} · условий {4 * len(dataset)}")
    if test:
        checks.check_math(lm)
        log("[test] OK проекция в обе стороны и контроль равной нормы")
    params = fit_probes(lm, cfg, dataset, layers, out, log)
    collect(lm, cfg, dataset, layers, params, out, log, test)
    base, gen, probes, patch = (pd.read_csv(out / f"{k}_raw.csv")
                                for k in ("behavior", "generation", "readout", "patch"))
    validation = [b for b in dataset if b.split == "val" and b.family == "gate"]
    held_out = [b for b in dataset if b.split in {"iid", "ood", "late"} and b.family == "gate"]
    heads = circuit.run(lm, validation, held_out, patch, cfg, out, log)
    log("бутстреп и графики")
    plots.plot(out, *analysis.describe(cfg, out, base, gen, probes, patch, heads))
    if test:
        checks.check_outputs(cfg, out, layers, log)
    log("готово")
    print(shutil.make_archive(str(out), "zip", out), flush=True)


if __name__ == "__main__":
    main()
