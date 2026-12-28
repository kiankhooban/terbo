import pickle
import random
import sys

import pytest
from sacrebleu.metrics import TER
from sacrebleu.metrics.lib_ter import translation_edit_rate as expected_rate
from sacrebleu.significance import PairedTest

import terbo
import fuzz

HYPS = ["The cat's on a mat, 3.5 times.", "b a c d", "", "ΑΣ ΣΑΣ İstanbul ẞ", "x's. &amp;lt; 1-2"]
REFS = [["a cat's on the mat 3.5 times .", "a b c d", "x", "ας σας i̇stanbul ß", "x 's . < 1 - 2"],
        ["the cat is on the mat.", "d c b a", "", "ΑΣ. σας", None]]
OPTIONS = [{}, {"normalized": True}, {"no_punct": True, "case_sensitive": True},
           {"normalized": True, "no_punct": True, "asian_support": True}]


@pytest.mark.parametrize("seed", range(4))
def test_random_word_lists(seed):
    rng = random.Random(seed)
    for _ in range(25):
        fuzz.check_pair(rng)


@pytest.mark.parametrize("seed", range(4))
def test_random_texts(seed):
    rng = random.Random(seed)
    for _ in range(50):
        fuzz.check_texts(rng)


@pytest.mark.parametrize("n_hyp, n_ref", [
    (0, 0), (0, 3), (3, 0), (1, 1), (1, 50), (1, 51), (2, 101), (3, 400), (400, 3),
    (24, 24), (25, 25), (26, 24), (24, 25), (64, 65), (65, 64), (128, 129), (50, 200),
])
def test_beam_shapes(n_hyp, n_ref):
    rng = random.Random(n_hyp * 1000 + n_ref)
    for vocab in (2, 30):
        hyp, ref = fuzz.words(rng, n_hyp, vocab), fuzz.words(rng, n_ref, vocab)
        assert terbo.translation_edit_rate(hyp, ref) == expected_rate(hyp, ref)


def test_reference_longer_than_mask_table():
    rng = random.Random(0)
    ref = fuzz.words(rng, 4200, 3000)
    hyp = ref[:100] + ref[104:300] + ref[100:104] + ref[300:]
    assert terbo.translation_edit_rate(hyp, ref) == expected_rate(hyp, ref)


def test_words_may_be_empty_or_contain_spaces():
    hyp, ref = ["", "a b", "c", "\ud800"], ["\ud800", "", "a b", "c"]
    assert terbo.translation_edit_rate(hyp, ref) == expected_rate(hyp, ref)


def test_lowercases_every_character_like_python():
    chars = [c for c in map(chr, range(sys.maxunicode + 1)) if not c.isspace()]
    words = ["A" + c + "B" for c in chars] + ["A" + c for c in chars]
    refs = terbo.TER()._cache_references([[" ".join(words[i:i + 500]) for i in range(0, len(words), 500)]])
    lowered = [w for segment in refs.__reduce__()[1][0] for w in segment[0]]
    assert [w.decode("utf-8", "surrogatepass") for w in lowered] == [w.lower() for w in words]


@pytest.mark.parametrize("options", OPTIONS)
def test_scores_and_signatures(options):
    want, got = TER(**options), terbo.TER(**options)
    a, b = want.corpus_score(HYPS, REFS, n_bootstrap=50), got.corpus_score(HYPS, REFS, n_bootstrap=50)
    assert vars(a) == vars(b)
    assert str(want.get_signature()) == str(got.get_signature())
    for i, hyp in enumerate(HYPS):
        refs = [stream[i] for stream in REFS if stream[i] is not None]
        assert vars(want.sentence_score(hyp, refs)) == vars(got.sentence_score(hyp, refs))


def test_cached_references_and_pickling():
    want = TER(references=REFS).corpus_score(HYPS, None).score
    metric = terbo.TER(references=REFS)
    assert metric.corpus_score(HYPS, None).score == want
    assert pickle.loads(pickle.dumps(metric)).corpus_score(HYPS, None).score == want


def test_paired_test_in_forked_workers():
    systems = [("a", HYPS * 40), ("b", HYPS[::-1] * 40), ("c", REFS[0] * 40)]
    refs = [REFS[0] * 40]

    def run(metric):
        terbo.TER(threads=4).corpus_score(HYPS * 40, refs)
        signatures, scores = PairedTest(systems, {"TER": metric}, None, n_samples=50, n_jobs=2)()
        return str(signatures["TER"]), scores["System"], [vars(s) for s in scores["TER"]]

    assert run(terbo.TER(references=refs)) == run(TER(references=refs))


@pytest.mark.parametrize("threads", [1, 2, 7, None])
def test_thread_count_does_not_change_results(threads):
    rng = random.Random(0)
    pairs = [fuzz.random_pair(rng) for _ in range(300)]
    hyps, refs = [" ".join(h) for h, _ in pairs], [" ".join(r) for _, r in pairs]
    one = terbo.TER(threads=1)._extract_corpus_statistics(hyps, [refs])
    assert terbo.TER(threads=threads)._extract_corpus_statistics(hyps, [refs]) == one


def test_errors():
    with pytest.raises(ValueError):
        terbo.TER(threads=0)
    with pytest.raises(TypeError):
        terbo.TER().corpus_score(["a", 3], [["a", "b"]])
    for metric in (TER(), terbo.TER()):
        with pytest.raises(RuntimeError):
            metric.corpus_score(["a"], None)
        with pytest.raises(ZeroDivisionError):
            metric.corpus_score(["a", "b"], [["a", None]])


@pytest.mark.parametrize("text, tokens", [
    ("It's James's.", "it 's james's ."),
    ("trans-\nlation yes\n-no", "translation yes -no"),
    ("カメラです", "カメラ です"),
    ("a <skipped>b", "a b"),
])
def test_fix_tokenizer_follows_tercom(text, tokens):
    metric = terbo.TER(normalized=True, asian_support=True, fix_tokenizer=True)
    refs = metric._cache_references([[text]])
    assert b" ".join(refs.__reduce__()[1][0][0][0]).decode() == tokens
    assert metric.sentence_score(text, [text]).score == 0
    assert "|tok:tercom-fixed|" in str(metric.get_signature())
    restored = pickle.loads(pickle.dumps(terbo.TER(True, asian_support=True, references=[[text]], fix_tokenizer=True)))
    assert restored.corpus_score([text], None).score == 0
