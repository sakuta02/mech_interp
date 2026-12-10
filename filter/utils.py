"""Вспомогательное: журнал с временем и фиксация seed."""

import os, random, time
import numpy as np


class Logger:
    """Печатает строку с временем и дописывает её в run.log."""
    def __init__(self, out_dir):
        """Создаёт папку результатов."""
        self.out_dir, self.t0 = out_dir, time.time()
        os.makedirs(out_dir, exist_ok=True)

    def __call__(self, *a):
        """Пишет сообщение в консоль и в run.log."""
        msg = f"[{time.strftime('%H:%M:%S')} +{(time.time() - self.t0) / 60:5.1f}м] " + " ".join(str(x) for x in a)
        print(msg, flush=True)
        with open(f"{self.out_dir}/run.log", "a") as f:
            f.write(msg + "\n")

    def progress(self, stage, total, every):
        """Возвращает функцию, которая пишет прогресс и оценку до конца этапа."""
        started = time.monotonic()
        self(f"{stage}: 0/{total}")

        def update(done, detail=""):
            if done == 1 or done == total or done % every == 0:
                remaining = round((time.monotonic() - started) * (total - done) / done)
                hours, rem = divmod(remaining, 3600)
                minutes, seconds = divmod(rem, 60)
                eta = f"{hours} ч {minutes:02d} мин" if hours else f"{minutes} мин {seconds:02d} с"
                msg = f"{stage}: {done}/{total} ({done / total:.1%})"
                msg += " · этап завершён" if done == total else f" · осталось ≈ {eta}"
                self(msg + (f" · {detail}" if detail else ""))

        return update


def set_seed(seed):
    """Фиксирует seed в random, numpy и torch."""
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
