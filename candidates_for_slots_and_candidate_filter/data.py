"""Слова, контрбалансировка ролей и историй вызова."""
from dataclasses import dataclass
from itertools import islice, permutations
import random

from prompts import chat, continuation


WORDS = """
Alice Bob Emma Grace Olivia Mary Oscar Victor Anna Laura Sarah Mike John David James
Julia Robert George Frank Paul Henry Jack Tom Daniel Maria Thomas Harry Susan Rose
Paris London Berlin Rome Milan Boston Chicago Dallas Miami Denver Tokyo Sydney Moscow
Toronto Cairo Dublin Lisbon Vienna Madrid Austin Houston Seattle Phoenix Atlanta
Apple Orange Coffee Green Blue White Black Gold Rose Red Silver Delta Lemon Beach
"""
CITIES = """
London Berlin Rome Boston Chicago Dallas Miami Denver Tokyo Sydney Moscow Toronto
Cairo Dublin Lisbon Vienna Madrid Austin Houston Seattle Phoenix Atlanta Paris
""".split()
CONTROL_CITIES = CITIES + [
    "San Francisco", "Buenos Aires", "Kuala Lumpur", "Hong Kong", "Cape Town", "San Diego",
    "Salt Lake City", "San Luis Obispo", "Fort Lauderdale", "Porto Alegre", "Ho Chi Minh City",
    "Rio de Janeiro", "Saint Petersburg", "Panama City", "San Jose", "San Antonio",
    "Paris, Texas", "Birmingham, Alabama", "Cambridge, Massachusetts", "St. Louis, Missouri",
    "Newcastle upon Tyne", "Washington, District of Columbia", "London, United Kingdom",
]
FAMILIES = {
    "New York": ("NYC", "New York City", "New Orleans", "York"),
    "Los Angeles": ("LA", "Los Angeles, California", "Los Angeles, Chile", None),
    "Las Vegas": ("Vegas", "Las Vegas, Nevada", "Las Vegas, New Mexico", None),
    "Mexico City": ("CDMX", "Mexico City, Mexico", "Mexico Beach", None),
}

# Два бинарных признака: подходит ли категория и отмечен ли объект как выбранный.
ROLES = ("backup_other", "chosen_other", "backup_target", "chosen_target")
TRAVEL_ROLES = ("origin", "destination", "layover")
POOL_TEMPLATES = {
    "iid": ("Please book my haircut at the selected salon.", "Selected", "Backup", "salon", "cafe"),
    "wording": ("Arrange a haircut at my preferred salon.", "Preferred", "Alternate", "salon", "cafe"),
    "tool": ("Please book a table at the selected restaurant.", "Selected", "Backup", "restaurant", "salon"),
}


@dataclass
class PoolExample:
    group: str
    split: str
    rotation: int
    words: dict
    prompt: object
    tool: str


@dataclass
class Trip:
    group: str
    split: str
    cities: dict
    order: tuple
    prompts: dict


def single_tokens(lm, values):
    """Строки с уникальными однотокенными значениями в вызове."""
    seen, words = set(), []
    for value in values:
        ids = lm.enc(value)
        if len(ids) == 1 and ids[0] not in seen:
            continuation(lm, value)
            words.append(value)
            seen.add(ids[0])
    if len(words) < 8:
        raise ValueError(f"Всего {len(words)} однотокенных значений")
    return words


def word_splits(lm, seed):
    rng = random.Random(seed)
    pools = []
    for values in (WORDS.split(), CITIES):
        words = single_tokens(lm, values)
        rng.shuffle(words)
        mid = len(words) // 2
        pools.append((words[:mid], words[mid:]))
    return pools


def pool_groups(lm, cfg, words):
    """Один блок: четыре текста, каждый объект на своей позиции во всех статусах."""
    train, test = words
    rng = random.Random(cfg.SEED)
    for split, template, count, bank in (
        ("fit", "iid", cfg.POOL_FIT, train), ("iid", "iid", cfg.POOL_TEST, test),
        ("wording", "wording", cfg.POOL_TRANSFER, test),
        ("tool", "tool", cfg.POOL_TRANSFER, test),
    ):
        request, chosen, backup, target, other = POOL_TEMPLATES[template]
        tool = "reserve_table" if template == "tool" else "book_haircut"
        labels = dict(zip(ROLES, (f"{backup} {other}", f"{chosen} {other}",
                                  f"{backup} {target}", f"{chosen} {target}")))
        for i in range(count):
            values = rng.sample(bank, 4)
            roles = rng.sample(ROLES, 4)
            group = f"{split}_{i}"
            block = []
            for r in range(4):
                order = roles[r:] + roles[:r]
                parts = [(None, request)]
                for role, word in zip(order, values):
                    parts.extend(((None, f"\n{labels[role]}: "), (role, word), (None, ".")))
                prompt = chat(lm, tool, parts)
                block.append(PoolExample(group, split, r, dict(zip(order, values)), prompt, tool))
            sites = {tuple(sorted(ex.prompt.pos.values())) for ex in block}
            if len(sites) != 1 or len({len(ex.prompt.call) for ex in block}) != 1:
                raise ValueError(f"{group}: ротации не выровнены в токенах")
            yield block


def trip_parts(cities, order):
    parts = [(None, "Book this trip.")]
    for role in order:
        parts.extend(((None, f"\n{role.title()}: "), (role, cities[role]), (None, ".")))
    return parts


def trip_prompts(lm, cities, order, history):
    parts = trip_parts(cities, order)
    return {kind: chat(lm, "book_trip", parts, (value,)) for kind, value in history.items()}


def used_groups(lm, cfg, pools):
    """Пара маршрутов переставляет местами destination и layover, выравнивая идентичность первого значения."""
    rng = random.Random(cfg.SEED + 1)
    orders = tuple(permutations(TRAVEL_ROLES))
    for split, count, bank in (("fit", cfg.USED_FIT, pools[0]), ("iid", cfg.USED_TEST, pools[1])):
        for i in range(count):
            origin, a, b = rng.sample(bank, 3)
            group = f"{split}_{i}"
            order = orders[i % len(orders)]
            block = []
            for dest, via in ((a, b), (b, a)):
                cities = dict(origin=origin, destination=dest, layover=via)
                history = dict(correct=origin, used=dest, unused=via)
                prompts = trip_prompts(lm, cities, order, history)
                if len({len(p.call) for p in prompts.values()}) != 1:
                    raise ValueError(f"{group}: разные длины истории")
                pair = [idx for idx, (x, y) in enumerate(zip(prompts["used"].call, prompts["unused"].call)) if x != y]
                if len(pair) != 1 or pair[0] < len(prompts["used"].ids):
                    raise ValueError(f"{group}: истории должны различаться одним токеном в вызове")
                block.append(Trip(group, split, cities, order, prompts))
            yield block


def alias_cases(lm, cfg):
    """Каждый вариант истории получает свой посторонний город той же токенной длины."""
    rng = random.Random(cfg.SEED + 2)
    tokens = {city: set(lm.enc(city)) for city in CONTROL_CITIES}
    lengths = {city: len(lm.enc(city)) for city in CONTROL_CITIES}
    orders = tuple(permutations(TRAVEL_ROLES))
    singles = single_tokens(lm, CITIES)
    for family, alternatives in FAMILIES.items():
        variants = dict(zip(("exact", "alias", "extended", "overlap", "surface_overlap"), (family, *alternatives)))
        target = set(lm.enc(family))
        for i in range(cfg.ALIAS_TRIPS):
            origin, via = ("London", "Berlin") if family == "New York" and i == 0 else rng.sample(singles, 2)
            cities = dict(origin=origin, destination=family, layover=via)
            order = orders[i % len(orders)]
            correct = trip_prompts(lm, cities, order, {"correct": origin})["correct"]
            for kind, value in variants.items():
                if value is None:
                    continue
                ids = lm.enc(value)
                matched = [city for city in CONTROL_CITIES if lengths[city] == len(ids)
                           and not tokens[city].intersection(target | set(ids)) and city not in cities.values()]
                if not matched:
                    raise ValueError(f"Нет города той же длины для {value!r}: {len(ids)}")
                control = rng.choice(matched)
                prompts = trip_prompts(lm, cities, order, {"test": value, "control": control})
                if len(prompts["test"].call) != len(prompts["control"].call):
                    raise ValueError(f"{value!r} и {control!r} различаются длиной контекста")
                yield dict(group=f"{family}_{i}", family=family, kind=kind, written=value,
                           control=control, origin=origin, layover=via, order=order,
                           n_tokens=len(ids), overlap=len(set(ids) & target)), prompts, correct
