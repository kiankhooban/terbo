# terbo

[TER](https://aclanthology.org/2006.amta-papers.25/) and [chrF](https://aclanthology.org/W15-3049/)
of [sacreBLEU](https://github.com/mjpost/sacrebleu), rewritten in Rust. TER is hundreds to thousands
of times faster, chrF about 20 to 27 times on one thread.

Scores are the same as those of sacreBLEU 2.6, with one exception: TER with `normalized=True` is
[corrected](#ter-with-normalizedtrue), because sacreBLEU gets it wrong. `sacrebleu_compat=True`
returns the scores of sacreBLEU there too.

## Install

Python 3.10 or newer. Until there is a release on PyPI, this builds from source and needs
[Rust](https://rustup.rs) 1.88 or newer:

```sh
pip install git+https://github.com/kiankhooban/terbo
```

## Use

```python
from terbo import CHRF, TER

hypotheses = ["the cat sat on the mat", "a dog barks"]
references = [
    ["on the mat sat the cat", "a dog is barking"],  # first reference of each segment
    ["the cat sat on a mat", None],                  # second reference, None where there is none
]
print(TER().corpus_score(hypotheses, references))
print(CHRF(word_order=2).corpus_score(hypotheses, references))
print(TER().sentence_score("a dog barks", ["a dog is barking", "the dog barks"]))
```

The classes are subclasses of those in `sacrebleu.metrics`. Options, signatures, cached references,
bootstrap resampling and `PairedTest` work as they do there.

To speed up code that calls sacreBLEU itself, run this before that code imports it:

```python
import terbo
terbo.patch_sacrebleu()
```

`sacrebleu.corpus_ter`, `sacrebleu.corpus_chrf`, `sacrebleu.TER` and the like then use terbo and
return the scores of sacreBLEU, `normalized=True` included. The `terbo` command does the same for
the `sacrebleu` command line:

```sh
terbo reference.txt -i output.txt -m ter chrf
```

## Speed

One WMT system output against two references, on an Intel i3-6006U (2 cores, 4 threads). Documents
are 10 sentences joined together. sacreBLEU 2.6.0 ran once, terbo is the best of 10 runs. The
normalized row uses `sacrebleu_compat=True`.

| Input | sacreBLEU | terbo, 1 thread | terbo, 4 threads | Speedup |
|---|---|---|---|---|
| TER, en-de, 2037 sentences | 7.3 s | 28.0 ms | 16.0 ms | 262x / 459x |
| TER, cs-en, 1448 sentences | 11.4 s | 22.6 ms | 11.6 ms | 502x / 980x |
| TER, en-zh, 2037 sentences, normalized | 77.8 s | 66.5 ms | 33.2 ms | 1169x / 2344x |
| TER, en-de, 204 documents | 414 s | 83.1 ms | 40.2 ms | 4985x / 10313x |
| TER, cs-en, 145 documents | 939 s | 99.6 ms | 48.9 ms | 9424x / 19208x |

chrF on one thread is 27 times faster than sacreBLEU on en-de sentences and 22 times on documents, with
`word_order=2` 25 and 19 times.

To reproduce: `python bench/data.py DATA`, then `python bench/bench.py DATA --sacrebleu`.

## Are the scores the same?

The statistics of every segment are compared with sacreBLEU for equality, without a tolerance: for
TER on 94,742 segments from 67 WMT21 and WMT22 systems, for chrF on 30,088, and for both on random
inputs. The sacreBLEU version is pinned because a change there would need the same change here.

| TER setting | Scores | Signature |
|---|---|---|
| Any options except `normalized` | identical | identical |
| `normalized=True` | corrected | `tok:tercom-fixed-1` |
| `normalized=True, sacrebleu_compat=True` | identical, errors included | identical |

## TER with `normalized=True`

With `normalized=True`, sacreBLEU 2.6.0 differs from the original
[Tercom](https://github.com/jhclark/tercom) in four ways. terbo produces the same tokens as the
Java code of Tercom on 236,610 texts.

| Error in sacreBLEU | Hypothesis | Reference | sacreBLEU | terbo |
|---|---|---|---|---|
| References are normalized twice ([#324](https://github.com/mjpost/sacrebleu/issues/324)) | `It is James's.` | `It is James's.` | 40 | 0 |
| Words hyphenated across lines are not joined | `a good trans-⏎lation` | `a good translation` | 66.7 | 0 |
| Runs of kana are not split off ([#314](https://github.com/mjpost/sacrebleu/pull/314)) | `カメラです` (with `asian_support=True`) | `カメラでした` | 100 | 50 |
| `<skipped>` tags are kept | `a <skipped> b` | `a b` | 150 | 0 |

Effect on WMT system scores, with `asian_support=True` for Chinese and Japanese:

| Languages | Systems | Mean, sacreBLEU | Mean, terbo | Largest change | Same ranking |
|---|---|---|---|---|---|
| en-ja | 15 | 60.83 | 57.03 | 4.79 | no |
| cs-en | 11 | 31.46 | 31.46 | 0.0015 | yes |
| en-de | 9 | 37.77 | 37.77 | 0.0005 | yes |
| de-en | 19 | 36.93 | 36.93 | 0 | yes |
| en-zh | 13 | 27.96 | 27.96 | 0 | yes |

## Limits

- Metrics with overridden tokenization or statistics are scored by the sacreBLEU code, at its speed.
  With `normalized=True` such a TER needs `sacrebleu_compat=True`.
- `terbo.translation_edit_rate` accepts lists of strings only.

## How it works

sacreBLEU recomputes a beam-limited edit distance, cell by cell, for every phrase it tries to move.
terbo stores a matrix row as two 64-bit masks and computes it with a few instructions. It skips
moves that provably cannot beat the best one found, and stops evaluating a move once it falls behind.

For chrF, the n-grams of the hypothesis form a trie. One walk of a reference through it counts the
matches of all orders.

## Development

Needs Rust 1.88 or newer.

```sh
pip install maturin pytest
maturin develop --release
python -m pytest tests
python tests/fuzz.py 60
```

`tests/tercom.py` explains the comparison with Tercom.

Apache-2.0. The TER tokenizer and search are modified from sacreBLEU, copyright 2020 Memsource.
