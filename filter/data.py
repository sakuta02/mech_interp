"""Блоки с независимой сменой требования и предпочтений."""
from dataclasses import dataclass
import random


NAMES = """
Alice Bob Emma Grace Olivia Mary Oscar Victor Anna Laura Sarah Mike John David James
Julia Robert George Frank Paul Henry Jack Tom Daniel Maria Thomas Harry Susan Rose
Paris London Berlin Rome Milan Boston Chicago Dallas Miami Denver Tokyo Sydney
Toronto Cairo Dublin Lisbon Vienna Madrid Austin Houston Seattle Phoenix Atlanta
Apple Orange Green Blue White Black Gold Red Silver Delta Lemon Beach
""".split()
SCHEMA = [{
    "type": "function",
    "function": {
        "name": "reserve_table", "description": "Reserve a table at a restaurant.",
        "parameters": {
            "type": "object", "required": ["venue"],
            "properties": {"venue": {"type": "string", "description": "Exact name of the restaurant"}},
        },
    },
}]
OPEN = '<function name="reserve_table"><param name="venue">'
CLOSE = '</param></function>'
# Порядок ролей A, B, C, D. Генератор перемешивает их отображение на строки.
CROSS_RANK = ((4, 2, 3, 1), (1, 3, 2, 4))
GATE_RANK = ((5, 1, 2, 3), (5, 1, 4, 3))
BACKUP_RANK = ((4, 3, 2, 1), (4, 2, 3, 1))


@dataclass
class Example:
    condition: tuple
    user: str
    chat: list
    call: list
    positions: tuple
    eligible: tuple
    priority: tuple

    @property
    def winner(self):
        return max((i for i in range(4) if self.eligible[i]), key=self.priority.__getitem__)

    @property
    def order(self):
        return sorted(range(4), key=self.priority.__getitem__, reverse=True)


@dataclass
class Block:
    id: str
    split: str
    family: str
    names: tuple
    token_ids: tuple
    examples: dict
    roles: tuple


def split_names(lm, seed):
    lead = lm.enc(OPEN)
    names = {}
    for name in NAMES:
        token = lm.enc(name)
        if len(token) == 1 and lm.enc(OPEN + name + CLOSE) == lead + token + lm.enc(CLOSE):
            names.setdefault(token[0], name)
    names = list(names.values())
    if len(names) < 16:
        raise ValueError(f"Недостаточно однотокенных названий: {len(names)}")
    random.Random(seed).shuffle(names)
    cut = len(names) // 2
    val = cut + (len(names) - cut) // 2
    return names[:cut], names[cut:val], names[val:]


def encode(lm, parts, condition, eligible, priority):
    user = "".join(s for _, s in parts)
    chat = lm.tok.apply_chat_template([{"role": "user", "content": user}],
                                     tools=SCHEMA, add_generation_prompt=True,
                                     tokenize=False, enable_thinking=False)
    encoded = lm.tok(chat + OPEN, add_special_tokens=False, return_offsets_mapping=True)
    ids = lm.enc(chat)
    call = encoded["input_ids"]
    if call[:len(ids)] != ids:
        raise ValueError("Начало XML меняет токены чат-шаблона")
    cursor = chat.rindex(user)
    positions = [None] * 4
    for role, part in parts:
        end = cursor + len(part)
        if role is not None:
            span = [(i, a, b) for i, (a, b) in enumerate(encoded["offset_mapping"]) if a < end and b > cursor]
            if not span or span[0][1] < cursor - 1 or span[-1][2] != end:
                raise ValueError(f"Границы названия не совпадают с токенами: {part!r}")
            positions[role] = span[-1][0]
        cursor = end
    return Example(condition, user, ids, call, tuple(positions), eligible, priority)


def make_block(lm, rng, bank, split, number, family):
    names = tuple(rng.sample(bank, 4))
    ids = tuple(lm.enc(name)[0] for name in names)
    a, b, c, d = roles = tuple(rng.sample(range(4), 4))
    ramp = {a, b, c} if family == "backup" else {a, b}
    priorities = {"cross": CROSS_RANK, "gate": GATE_RANK, "backup": BACKUP_RANK}[family]
    examples = {}
    for first in range(2):
        for rank in range(2):
            required = 0 if family == "backup" else first
            closed = {a} if family == "backup" and first else set()
            eligible = tuple(i not in closed and ((i in ramp) == (required == 0)) for i in range(4))
            ranks = dict(zip(roles, priorities[rank]))
            priority = tuple(ranks[i] for i in range(4))
            if split == "ood":
                wanted = ("step-free access", "open-air seating")[required]
                features = ("a ramp at the door", "a table in the yard")
                rule = f"I need a table somewhere with {wanted}."
                start = ("Use reserve_table to book a restaurant and return its exact name. "
                         "Keep only open venues that meet my requirement. "
                         "From these venues pick the highest score.")
            else:
                wanted = ("ramp", "patio")[required]
                features = ("ramp", "patio")
                rule = f"I need a table at a restaurant with a {wanted}."
                start = ("Record only the exact restaurant name in reserve_table. "
                         "The restaurant must be available and have the requested amenity. "
                         "First discard every restaurant with a different amenity or status closed. "
                         "Of the restaurants left, choose the one with the largest priority score.")
            parts = [(None, start)]
            if split != "late":
                parts.append((None, "\n" + rule))
            for i, name in enumerate(names):
                feature = features[int(i not in ramp)]
                status = "closed" if i in closed else "open"
                label = "score" if split == "ood" else "priority score"
                parts.extend(((None, f"\nRestaurant ({status}; amenity {feature}; {label} {ranks[i]}): "),
                              (i, name), (None, ".")))
            if split == "late":
                parts.append((None, "\n" + rule))
            key = first, rank
            examples[key] = encode(lm, parts, key, eligible, priority)
    block = Block(f"{split}_{number}_{family}", split, family, names, ids, examples, roles)
    validate(block)
    return block


def validate(block):
    exs = list(block.examples.values())
    sites = {(len(ex.chat), len(ex.call), ex.positions, tuple(ex.call[p] for p in ex.positions)) for ex in exs}
    if len(sites) != 1:
        raise ValueError(f"{block.id}: длины, позиции или токены названий расходятся {sites}")
    if block.split == "late" and block.family != "backup":
        end = max(exs[0].positions) + 1
        for rank in range(2):
            if block.examples[0, rank].call[:end] != block.examples[1, rank].call[:end]:
                raise ValueError(f"{block.id}: требование изменило префикс списка")
    a, b, c, d = block.roles
    expected = {"cross": (a, b, c, d), "gate": (a, a, d, c), "backup": (a, a, b, c)}
    if tuple(ex.winner for ex in exs) != expected[block.family]:
        raise ValueError(f"{block.id}: неправильная разметка победителей")


def blocks(lm, cfg, banks):
    rng = random.Random(cfg.SEED + 1)
    for split, count in (("fit", cfg.FIT), ("val", cfg.VAL), ("iid", cfg.IID),
                         ("ood", cfg.OOD), ("late", cfg.LATE)):
        bank = banks[0 if split == "fit" else 1 if split == "val" else 2]
        for number in range(count):
            for family in ("cross", "gate", "backup"):
                yield make_block(lm, rng, bank, split, number, family)
