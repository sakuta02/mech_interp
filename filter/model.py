"""Загрузка MiniCPM и хуки на входы слоёв TransformerBridge."""
import torch
from transformer_lens.model_bridge import TransformerBridge


RESID = "blocks.{}.hook_resid_pre".format


class LM:
    def __init__(self, cfg, log):
        device = cfg.DEVICE
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        log(f"загрузка {cfg.MODEL} на {device}")
        self.model = TransformerBridge.boot_transformers(cfg.MODEL, device=device,
                                                         dtype=torch.bfloat16, trust_remote_code=True)
        self.model.eval()
        self.tok = self.model.tokenizer
        self.n_layers = self.model.cfg.n_layers
        log(f"модель загружена, слоёв: {self.n_layers}")

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def tensor(self, ids):
        return torch.tensor(ids, device=self.device)

    def logits(self, x, hooks=(), keep=1):
        return self.model.run_with_hooks(x, fwd_hooks=list(hooks), logits_to_keep=keep,
                                         use_cache=False)[:, -keep:].float()


def edit(rows, positions, values):
    """Добавляет отдельную правку на каждой паре строки и позиции."""
    def apply(act, hook):
        act[rows, positions] = (act[rows, positions].float() + values).to(act.dtype)
        return act
    return apply
