"""Compare with sacreBLEU on random inputs: python tests/fuzz.py SECONDS [SEED]"""
import random
import sys
import time

from sacrebleu.metrics import CHRF, TER
from sacrebleu.metrics.lib_ter import translation_edit_rate as expected_rate

import terbo

ALPHABETS = [
    "aB1.,-'s \n&;",
    "ab09.,- ",
    " \t\n\x1c\x1f\x0b\x85\xa0\u2003\u3000\u200bab",
    "\u3042\u30a2\u31f0\u4e00\u3400\u3201\u3f22\u3f23\u3002\uff0e\uff0c\u30fb a.",
    "\u0130\u03a3\u03c3\u00df\u01c5\U00010400 aA'",
    "\u03a3\u03c3\u0391\u03b1\u03ce\u0301\u00ad.' aA",
    "\ud800\udfff\U0010ffff aA.",
    "".join(map(chr, range(32, 127))),
]
PIECES = ["&quot;", "&amp;", "&lt;", "&gt;", "&amp;lt;", "&amp;amp;", "&AMP;", "'s ", "\n-", "3.5", "1-2", "..", ",."]
SIZES = [(1, 8)] * 4 + [(1, 24)] * 4 + [(24, 30)] * 4 + [(30, 70)] * 2 + [(60, 130), (1, 200)]


def words(rng, n, vocab):
    return [str(int(vocab * rng.random() ** 2)) for _ in range(n)]


def perturb(rng, ref, vocab):
    hyp = list(ref)
    for _ in range(rng.randint(0, 6)):
        if len(hyp) > 2:
            i, j = sorted(rng.sample(range(len(hyp)), 2))
            block = hyp[i:min(j, i + 14)]
            del hyp[i:i + len(block)]
            at = rng.randint(0, len(hyp))
            hyp[at:at] = block
    rate = rng.choice([0, .1, .3, .6])
    hyp = [w for w in hyp if rng.random() > rate / 3]
    return [str(rng.randrange(vocab)) if rng.random() < rate else w for w in hyp]


def random_pair(rng):
    vocab = rng.choice([1, 2, 4, 15, 60, 1000])
    ref = words(rng, rng.randint(*rng.choice(SIZES)), vocab)
    kind = rng.random()
    if kind < .6:
        return perturb(rng, ref, vocab), ref
    if kind < .9:
        return words(rng, rng.randint(*rng.choice(SIZES)), vocab), ref
    return words(rng, rng.randint(0, 4), vocab), words(rng, rng.randint(0, 260), vocab)


def random_text(rng):
    alphabet = rng.choice(ALPHABETS)
    return "".join(rng.choice(PIECES) if rng.random() < .15 else rng.choice(alphabet)
                   for _ in range(rng.randint(0, 40)))


def check_pair(rng):
    hyp, ref = random_pair(rng)
    expected, actual = expected_rate(hyp, ref), terbo.translation_edit_rate(hyp, ref)
    assert actual == expected, (hyp, ref, expected, actual)


def check_texts(rng):
    options = dict(zip(("normalized", "no_punct", "asian_support", "case_sensitive"),
                       (rng.random() < .5 for _ in range(4))))
    n_refs = rng.randint(1, 3)
    segments = []
    for _ in range(20):
        hyp = random_text(rng)
        refs = [hyp + random_text(rng) if rng.random() < .5 else random_text(rng) for _ in range(n_refs)]
        segments.append((hyp, refs))
    hyps = [hyp for hyp, _ in segments]
    streams = list(zip(*(refs for _, refs in segments)))
    expected = TER(**options)._extract_corpus_statistics(hyps, streams)
    actual = terbo.TER(**options, threads=rng.randint(1, 3), sacrebleu_compat=True)._extract_corpus_statistics(hyps, streams)
    for segment, want, got in zip(segments, expected, actual, strict=True):
        assert got == want, (options, segment, want, got)


def check_chrf(rng):
    options = {"char_order": rng.randint(1, 8), "word_order": rng.randint(0, 3), "beta": rng.choice([0, 1, 2, 3, .5]),
               **{name: rng.random() < .5 for name in ("lowercase", "whitespace", "eps_smoothing")}}
    n_refs = rng.randint(1, 3)
    hyps = [random_text(rng) for _ in range(20)]
    streams = [[hyp[:rng.randint(0, 40)] + random_text(rng) if rng.random() < .7 else random_text(rng)
                for hyp in hyps] for _ in range(n_refs)]
    want = CHRF(**options)._extract_corpus_statistics(hyps, streams)
    got = terbo.CHRF(**options, threads=rng.randint(1, 3))._extract_corpus_statistics(hyps, streams)
    assert got == want, (options, hyps, streams)


if __name__ == "__main__":
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    end = time.monotonic() + float(sys.argv[1])
    pairs = texts = 0
    while time.monotonic() < end:
        check_pair(rng)
        pairs += 1
        for _ in range(5):
            check_texts(rng)
            check_chrf(rng)
            texts += 20
    print(f"{pairs} word list pairs and {texts} segments match for TER and chrF")
