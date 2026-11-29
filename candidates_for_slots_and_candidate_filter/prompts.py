"""Чат-шаблон MiniCPM и разметка токенов во входе и вызове."""
from dataclasses import dataclass


CLOSE = "</param>"
CALL_END = "</function>"
TOOLS = {
    "book_haircut": ("Book a haircut.", {"salon": "Name of the salon to book"}),
    "reserve_table": ("Reserve a table.", {"restaurant": "Name of the restaurant to book"}),
    "book_trip": ("Book a trip.", {
        "origin": "City the trip starts from",
        "destination": "City the trip ends in",
        "layover": "City of the intermediate stop",
    }),
}


@dataclass
class Prompt:
    """Токены запроса, начала вызова и позиции последнего токена упоминаний."""
    user: str
    ids: list
    call: list
    pos: dict


def param_start(key):
    return f'<param name="{key}">'


def chat(lm, tool, parts, history=()):
    """Собирает списки токенов, обрезанные перед значением текущего поля."""
    user = "".join(value for _, value in parts)
    desc, fields = TOOLS[tool]
    props = {key: {"type": "string", "description": value} for key, value in fields.items()}
    schema = [{"type": "function", "function": {"name": tool, "description": desc,
               "parameters": {"type": "object", "properties": props, "required": list(props)}}}]
    text = lm.tok.apply_chat_template([{"role": "user", "content": user}], tools=schema,
                                      add_generation_prompt=True, tokenize=False, enable_thinking=False)
    prefix = f'<function name="{tool}">'
    for (key, _), value in zip(fields.items(), history):
        prefix += param_start(key) + value + CLOSE
    prefix += param_start(tuple(fields)[len(history)])
    call = text + prefix
    encoded = lm.tok(call, add_special_tokens=False, return_offsets_mapping=True)
    ids = lm.enc(text)
    if encoded["input_ids"][:len(ids)] != ids:
        raise ValueError("Начало вызова меняет токены чат-шаблона")
    cursor = text.rindex(user)
    positions = {}
    for role, value in parts:
        end = cursor + len(value)
        if role:
            overlap = [(i, a, b) for i, (a, b) in enumerate(encoded["offset_mapping"])
                       if a < end and b > cursor]
            if not overlap or overlap[0][1] < cursor - 1 or overlap[-1][2] != end:
                raise ValueError(f"Нет точных границ токенов для {role}: {value!r}")
            positions[role] = overlap[-1][0]
        cursor = end
    return Prompt(user, ids, encoded["input_ids"], positions)


def continuation(lm, value):
    """Токены значения и закрывающего тега с проверкой границ в контексте."""
    prefix = param_start("destination")
    head = lm.enc(prefix)
    answer = lm.enc(prefix + value + CLOSE)
    ids = lm.enc(value)
    if answer != head + ids + lm.enc(CLOSE):
        raise ValueError(f"Неаддитивная токенизация значения {value!r}")
    return answer[len(head):]
