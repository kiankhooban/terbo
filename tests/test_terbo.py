import pickle
import random
import signal
import subprocess
import sys
import time

import pytest
from sacrebleu.metrics import CHRF, TER
from sacrebleu.metrics.lib_ter import translation_edit_rate as expected_rate
from sacrebleu.significance import PairedTest

import terbo
import fuzz

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX processes and signals")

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
    want, got = TER(**options), terbo.TER(**options, sacrebleu_compat=True)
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


@posix_only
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
def test_normalization_follows_tercom(text, tokens):
    metric = terbo.TER(normalized=True, asian_support=True)
    refs = metric._cache_references([[text]])
    assert b" ".join(refs.__reduce__()[1][0][0][0]).decode() == tokens
    assert metric.sentence_score(text, [text]).score == 0
    assert "|tok:tercom-fixed-1|" in str(metric.get_signature())
    restored = pickle.loads(pickle.dumps(terbo.TER(True, asian_support=True, references=[[text]])))
    assert restored.corpus_score([text], None).score == 0


def test_capital_sigma_before_every_character():
    chars = [c for c in map(chr, range(sys.maxunicode + 1)) if not c.isspace()]
    words = ["AΣ" + c for c in chars]
    refs = terbo.TER()._cache_references([words])
    lowered = [segment[0][0] for segment in refs.__reduce__()[1][0]]
    assert [w.decode("utf-8", "surrogatepass") for w in lowered] == [w.lower() for w in words]


def test_overridden_hooks_are_used():
    def customize(base):
        class Preprocess(base):
            def _preprocess_segment(self, sent):
                return sent.replace("x", "y")

        class Statistics(base):
            def _compute_segment_statistics(self, hypothesis, ref_kwargs):
                return [7, 10.0]

        reverse = base()
        reverse.tokenizer = lambda sent: sent[::-1]
        return Preprocess(), Statistics(), reverse

    for want, got in zip(customize(TER), customize(terbo.TER)):
        for hyp, ref in (("x", "y"), ("ab", "ba")):
            assert vars(got.sentence_score(hyp, [ref])) == vars(want.sentence_score(hyp, [ref]))


def test_option_values():
    for base in (TER, terbo.TER):
        metric = base()
        metric.no_punct = True
        assert metric.sentence_score("a.", ["a"]).score == 100
        assert base(normalized=1, no_punct=None).sentence_score("a.", ["a ."]).score == 0
    with pytest.raises(TypeError):
        terbo.TER(threads=1.5)


@posix_only
def test_refused_threads_are_not_needed():
    code = """
import resource, terbo
resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
hyps = ["a b c d"] * 5000
print(terbo.TER(threads=8).corpus_score(hyps, [hyps]).score, terbo.TER(threads=10**6).corpus_score(["a"], [["a"]]).score)
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout.split() == ["0.0", "0.0"], done.stderr


@posix_only
def test_interrupt_stops_scoring():
    rng = random.Random(0)
    refs = [fuzz.words(rng, 250, 5000) for _ in range(100)]
    hyps = [" ".join(fuzz.perturb(rng, ref, 5000)) for ref in refs] * 60
    metric = terbo.TER(threads=1, references=[[" ".join(ref) for ref in refs] * 60])
    start = time.monotonic()
    metric.corpus_score(hyps, None)
    full = time.monotonic() - start

    previous = signal.signal(signal.SIGALRM, signal.default_int_handler)
    start = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            signal.setitimer(signal.ITIMER_REAL, full / 10)
            metric.corpus_score(hyps, None)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert time.monotonic() - start < full / 2


@pytest.mark.parametrize("options", [o for o in OPTIONS if "normalized" not in o] + [{"asian_support": True}])
def test_default_equals_sacrebleu_without_normalization(options):
    want, got = TER(**options), terbo.TER(**options)
    assert vars(want.corpus_score(HYPS, REFS)) == vars(got.corpus_score(HYPS, REFS))
    assert str(want.get_signature()) == str(got.get_signature())


def test_custom_tokenizer_needs_compat_when_normalized():
    metric = terbo.TER(normalized=True)
    metric.tokenizer = str.lower
    with pytest.raises(TypeError):
        metric.sentence_score("a", ["a"])


@pytest.mark.parametrize("seed", range(4))
def test_random_chrf(seed):
    rng = random.Random(seed)
    for _ in range(100):
        fuzz.check_chrf(rng)


@pytest.mark.parametrize("options", [
    {}, {"word_order": 2}, {"lowercase": True, "whitespace": True}, {"eps_smoothing": True, "beta": 1},
    {"char_order": 0, "word_order": 2},
])
def test_chrf_scores_and_signatures(options):
    want, got = CHRF(**options), terbo.CHRF(**options)
    a, b = want.corpus_score(HYPS, REFS, n_bootstrap=50), got.corpus_score(HYPS, REFS, n_bootstrap=50)
    assert vars(a) == vars(b)
    assert str(want.get_signature()) == str(got.get_signature())
    cached = pickle.loads(pickle.dumps(terbo.CHRF(**options, references=REFS)))
    assert vars(cached.corpus_score(HYPS, None)) == vars(want.corpus_score(HYPS, REFS))


def test_overridden_chrf_hooks_are_used():
    def customize(base):
        class Punctuation(base):
            def _remove_punctuation(self, sent):
                return sent.split()

        return Punctuation(word_order=2)

    want, got = customize(CHRF), customize(terbo.CHRF)
    assert vars(want.sentence_score("a b.", ["a b ."])) == vars(got.sentence_score("a b.", ["a b ."]))


def test_patched_sacrebleu_keeps_its_scores():
    code = """
import sys, sacrebleu, terbo
def scores():
    hyps, refs = ["It is James's.", "a b c d"], [["It is James's.", "b a c d"]]
    return [sacrebleu.corpus_ter(hyps, refs, normalized=n).score for n in (False, True)] + [
        sacrebleu.sentence_ter(hyps[0], refs[0][:1], normalized=True).score,
        sacrebleu.corpus_chrf(hyps, refs).score, sacrebleu.sentence_chrf(hyps[1], refs[0][1:]).score]
before = scores()
terbo.patch_sacrebleu()
assert scores() == before
assert issubclass(sacrebleu.metrics.METRICS["TER"], terbo.TER) and issubclass(sacrebleu.TER, terbo.TER)
from sacrebleu.metrics.chrf import CHRF
from sacrebleu.metrics.ter import TER
assert issubclass(TER, terbo.TER) and issubclass(CHRF, terbo.CHRF)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_command_line_matches_sacrebleu(tmp_path):
    (tmp_path / "ref").write_text("It is James's.\nb a c d\n")
    (tmp_path / "hyp").write_text("It is James's.\na b c d\n")
    args = [str(tmp_path / "ref"), "-i", str(tmp_path / "hyp"), "-m", "ter", "chrf", "--ter-normalized"]
    want, got = (subprocess.run([sys.executable, "-m", module, *args], capture_output=True, text=True, check=True).stdout
                 for module in ("sacrebleu", "terbo"))
    assert want == got and "TER" in got


def test_reference_mistakes(caplog):
    for metric in (terbo.TER(), terbo.CHRF()):
        with pytest.raises(TypeError, match="list of reference streams"):
            metric.corpus_score(["the cat sat", "b c"], ["the cat sat", "b c"])
        caplog.clear()
        metric.corpus_score(["a", "x"], [["a"]])
        assert "only the first 1 segments" in caplog.text
        caplog.clear()
        metric.corpus_score(["a", "x"], [["a", "b"], ["c", None]])
        assert not caplog.text


def test_hooks_replaced_on_an_instance_are_used():
    for base in (TER, CHRF):
        want, got = base(), getattr(terbo, base.__name__)()
        want._preprocess_segment = got._preprocess_segment = lambda sent: "x"
        assert want.sentence_score("a", ["b"]).score == got.sentence_score("a", ["b"]).score


@pytest.mark.parametrize("length", [63, 64, 65, 128, 511, 512, 513, 2000])
def test_chrf_lengths(length):
    rng = random.Random(length)
    for alphabet in ("ab", "abcdefgh .", "\u3042\u4e00\U0001f600a "):
        hyp = "".join(rng.choices(alphabet, k=length))
        refs = [hyp[length // 3:] + hyp[:length // 3], "".join(rng.choices(alphabet, k=length + 70)), hyp[:5]]
        for options in ({"whitespace": True}, {"whitespace": True, "word_order": 2}, {"char_order": 7, "word_order": 3}):
            want, got = CHRF(**options), terbo.CHRF(**options)
            assert vars(want.sentence_score(hyp, refs)) == vars(got.sentence_score(hyp, refs))
