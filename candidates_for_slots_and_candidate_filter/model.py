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

    def states(self, ids, positions, with_logits=False):
        """Снимает resid_pre на всех слоях; при необходимости также последние логиты."""
        states = torch.empty(self.n_layers, len(positions), self.model.cfg.d_model, device=self.device)

        def read(act, hook):
            states[hook.layer()] = act[0, positions].float()

        x = self.tensor([ids])
        hooks = [(lambda name: name.endswith("hook_resid_pre"), read)]
        if with_logits:
            logits = self.logits(x, hooks)[0, -1]
        else:
            self.model.run_with_hooks(x, fwd_hooks=hooks, return_type=None, logits_to_keep=1, use_cache=False)
            logits = None
        return states, logits

    def greedy(self, ids, n, hooks=(), stop=()):
        """Генерирует до тега закрытия или лимита, применяя тот же хук на каждом шаге."""
        new = []
        stop = set(stop) | {self.tok.eos_token_id}
        for _ in range(n):
            token = self.logits(self.tensor([ids + new]), hooks)[0, -1].argmax().item()
            new.append(token)
            if token in stop:
                break
        return self.tok.decode(new)


def edit(rows, positions, values, replace=False):
    """Пакетный хук: одна запись на пару (строка батча, позиция токена)."""
    def apply(act, hook):
        if replace:
            act[rows, positions] = values.to(act.dtype)
        else:
            act[rows, positions] = (act[rows, positions].float() + values).to(act.dtype)
        return act
    return apply
