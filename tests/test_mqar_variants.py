"""§34 V8: the class and shift MQAR variants are well-formed and solvable only by the intended rule."""
import random

from src.data import mqar


def _parse(text):
    toks = text.split()[1:]
    ctx, qs = [], []
    stmts = [s.split() for s in " ".join(toks).split(";")[:-1]]
    for s in stmts:
        (ctx if s[0] == "M" else qs).append(s)
    return [(s[1], s[2]) for s in ctx], [(s[1], s[3]) for s in qs]


def test_class_variant_answers_follow_class_label():
    rng = random.Random(1)
    for n in (4, 16, 64):
        for _ in range(50):
            p = mqar.make_class_prompt(rng, n, 8)
            ctx, qs = _parse(p.text)
            label = {mqar.CLASS_OF[k]: v for k, v in ctx}
            assert len(label) == n                                    # n distinct classes
            ctx_keys = {k for k, _ in ctx}
            for q, a in qs:
                assert q not in ctx_keys                              # never a lookup of a seen key
                assert label[mqar.CLASS_OF[q]] == a
            assert [a for _, a in qs] == p.answers


def test_shift_variant_answers_follow_rule_and_are_unseen():
    rng = random.Random(2)
    for n in (2, 8, 32):
        for _ in range(50):
            p = mqar.make_shift_prompt(rng, n, 8)
            ctx, qs = _parse(p.text)
            x = lambda k: mqar.SHIFT_KEYS.index(k)
            y = lambda v: mqar.VALUES.index(v)
            bs = {(y(v) - x(k)) % 64 for k, v in ctx}
            assert len(bs) == 1                                       # one rule per prompt
            b = bs.pop()
            assert not {k for k, _ in qs} & {k for k, _ in ctx}       # queries unseen
            assert all(y(a) == (x(q) + b) % 64 for q, a in qs)


def test_variants_use_separate_streams_and_recall_is_default():
    assert mqar.MQARConfig().variant == "recall"
    a = mqar.MQARStream(10, mqar.MQARConfig((8,), 8, "class"), 0, 3)[0]
    b = mqar.MQARStream(10, mqar.MQARConfig((8,), 8, "recall"), 0, 3)[0]
    assert a != b
