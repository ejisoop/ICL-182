"""Multi-query associative recall with independently sampled values."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from .generator import case_seed
from .recall import COMMANDS, VOCAB as RECALL_VOCAB

VALUES = [f"v{i}" for i in range(64)]
VOCAB = RECALL_VOCAB + VALUES
TOK2ID = {token: i for i, token in enumerate(VOCAB)}
VALUE_IDS = [TOK2ID[value] for value in VALUES]
VOCAB_SIZE = len(VOCAB)


def encode(text: str) -> list[int]:
    return [TOK2ID[token] for token in text.split()]


@dataclass(frozen=True)
class MQARConfig:
    n_choices: Sequence[int] = (4, 8, 16, 32, 64, 128, 256)
    n_query: int = 8
    variant: str = "recall"  # §34 V8: "recall" (MQAR) | "class" (few-shot classification) | "shift" (function inference)


@dataclass
class MQARPrompt:
    text: str
    n: int
    answers: list[str]
    ranks: list[int]


def make_prompt(rng: random.Random, n: int, n_query: int) -> MQARPrompt:
    keys = rng.sample(COMMANDS, n)
    values = rng.choices(VALUES, k=n)
    tokens = ["<bos>"]
    for key, value in zip(keys, values):
        tokens.extend(("M", key, value, ";"))
    ranks = rng.sample(range(n), min(n_query, n))
    answers = [values[rank] for rank in ranks]
    for rank, answer in zip(ranks, answers):
        tokens.extend(("Q", keys[rank], "->", answer, ";"))
    return MQARPrompt(" ".join(tokens), n, answers, ranks)


# ---- §34 V8 in-context learning variants. Same token grammar as MQAR ("M key value ;" then "Q key -> answer ;"),
# so training, scoring and probing are unchanged; only what the context implies about the answer differs.
N_CLASSES = 64                                   # "class": key c_i belongs to class i % 64 (fixed: learnable in weights)
CLASS_OF = {key: i % N_CLASSES for i, key in enumerate(COMMANDS)}
MEMBERS = [[key for i, key in enumerate(COMMANDS) if i % N_CLASSES == c] for c in range(N_CLASSES)]
SHIFT_KEYS = COMMANDS[:len(VALUES)]              # "shift": key c_x stands for the integer x in Z_64


def make_class_prompt(rng: random.Random, n: int, n_query: int) -> MQARPrompt:
    """n exemplars from n distinct classes, each bound to a random label; each query is a *different*
    member of a shown class and must get that class's label (never a key seen in the context)."""
    classes = rng.sample(range(N_CLASSES), n)
    exemplars = [rng.choice(MEMBERS[c]) for c in classes]
    labels = rng.choices(VALUES, k=n)
    tokens = ["<bos>"]
    for key, label in zip(exemplars, labels):
        tokens.extend(("M", key, label, ";"))
    ranks = rng.sample(range(n), min(n_query, n))
    answers = [labels[r] for r in ranks]
    for r, answer in zip(ranks, answers):
        query = rng.choice([k for k in MEMBERS[classes[r]] if k != exemplars[r]])
        tokens.extend(("Q", query, "->", answer, ";"))
    return MQARPrompt(" ".join(tokens), n, answers, ranks)


def make_shift_prompt(rng: random.Random, n: int, n_query: int) -> MQARPrompt:
    """Per-prompt rule y = x + b (mod 64) shown by n examples; queries are integers not in the context,
    so the answer must be inferred from the rule, not looked up."""
    b = rng.randrange(len(VALUES))
    xs = rng.sample(range(len(VALUES)), n + n_query)
    tokens = ["<bos>"]
    for x in xs[:n]:
        tokens.extend(("M", SHIFT_KEYS[x], VALUES[(x + b) % len(VALUES)], ";"))
    answers = [VALUES[(x + b) % len(VALUES)] for x in xs[n:]]
    for x, answer in zip(xs[n:], answers):
        tokens.extend(("Q", SHIFT_KEYS[x], "->", answer, ";"))
    return MQARPrompt(" ".join(tokens), n, answers, [-1] * n_query)


MAKERS = {"recall": make_prompt, "class": make_class_prompt, "shift": make_shift_prompt}


def solve(text: str) -> list[str]:
    """Parse the binding/query grammar and look up each key, ignoring the supplied answers."""
    bos, *tokens = text.split()
    if bos != "<bos>" or tokens[-1:] != [";"]:
        raise ValueError("expected a BOS token and semicolon-terminated statements")
    bindings: dict[str, str] = {}
    answers: list[str] = []
    for statement in " ".join(tokens).split(";")[:-1]:
        match statement.split():
            case ["M", key, value] if not answers and key in COMMANDS and value in VALUES:
                if key in bindings:
                    raise ValueError(f"duplicate binding for {key}")
                bindings[key] = value
            case ["Q", key, "->", _] if key in bindings:
                answers.append(bindings[key])
            case _:
                raise ValueError(f"invalid MQAR statement: {statement.strip()}")
    return answers


def sample_training_prompt(seed: int, cfg: MQARConfig) -> MQARPrompt:
    rng = random.Random(seed)
    return MAKERS[cfg.variant](rng, rng.choice(cfg.n_choices), cfg.n_query)


def fixed_set(split: str, cfg: MQARConfig, per_n: int, base_seed: int = 12345) -> list[dict]:
    """Generate a separate deterministic stream per split and binding load."""
    rows = []
    for n in cfg.n_choices:
        for index in range(per_n):
            name = f"mqar-{split}-{n}" if cfg.variant == "recall" else f"mqar-{cfg.variant}-{split}-{n}"
            rng = random.Random(case_seed(base_seed, name, index))
            prompt = MAKERS[cfg.variant](rng, n, cfg.n_query)
            rows.append({"id": f"{split}-{n}-{index}", "n": n, "text": prompt.text,
                         "answers": prompt.answers, "ranks": prompt.ranks})
    return rows


class MQARStream:
    """Map-style dataset with identical prompts across runs sharing a data seed."""

    cached = False

    def __init__(self, data_seed: int, cfg: MQARConfig, start_index: int, length: int):
        self.data_seed = data_seed
        self.cfg = cfg
        self.start_index = start_index
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        name = "mqar-train" if self.cfg.variant == "recall" else f"mqar-{self.cfg.variant}-train"
        seed = case_seed(self.data_seed, name, self.start_index + index)
        return encode(sample_training_prompt(seed, self.cfg).text)
