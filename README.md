# terbo

[TER](https://aclanthology.org/2006.amta-papers.25/) and [chrF](https://aclanthology.org/W15-3049/)
of [sacreBLEU](https://github.com/mjpost/sacrebleu), rewritten in Rust. TER is hundreds to thousands
of times faster and chrF 25 to 42 times on one thread, with the same scores by default. TER also
avoids the errors sacreBLEU makes when `normalized=True`.

```python
from terbo import CHRF, TER

TER().corpus_score(hypotheses, [references])
CHRF(word_order=2).corpus_score(hypotheses, [references])
```

Both subclass the metrics in `sacrebleu.metrics`: options, signatures, cached references, bootstrap
resampling and paired significance tests work as before.

## Speed

One WMT system output against two references, on an Intel i3-6006U (2 cores, 4 threads).
Documents are 10 sentences joined together. The normalized row uses `sacrebleu_compat=True`. sacreBLEU 2.6.0 ran once, terbo is the best of 10 runs.

| Input | sacreBLEU | terbo, 1 thread | terbo, 4 threads | Speedup |
|---|---|---|---|---|
| en-de, 2037 sentences | 7.3 s | 28.0 ms | 16.0 ms | 262x / 459x |
| cs-en, 1448 sentences | 11.4 s | 22.6 ms | 11.6 ms | 502x / 980x |
| en-zh, 2037 sentences, normalized | 77.8 s | 66.5 ms | 33.2 ms | 1169x / 2344x |
| en-de, 204 documents | 414 s | 83.1 ms | 40.2 ms | 4985x / 10313x |
| cs-en, 145 documents | 939 s | 99.6 ms | 48.9 ms | 9424x / 19208x |

Reproduce with `python bench/bench.py DATA --sacrebleu`. The last rows take sacreBLEU many minutes.

## TER scores compared with sacreBLEU

| Setting | Scores | Signature |
|---|---|---|
| `TER()` and any options except `normalized` | identical | identical |
| `TER(normalized=True)` | corrected | `tok:tercom-fixed` |
| `TER(normalized=True, sacrebleu_compat=True)` | identical, errors included | identical |

"Identical" is tested as equality of the statistics of every segment, without a tolerance: on 94,742
segments from 67 WMT21 and WMT22 systems, and on random and targeted inputs. The sacreBLEU version
is pinned because a change to its TER would need the same change here.

### What is corrected

With `normalized=True`, sacreBLEU 2.6.0 differs from the original
[Tercom](https://github.com/jhclark/tercom) in four ways. terbo produces the same tokens as the
Java code of Tercom on 236,610 texts.

| Error in sacreBLEU | Hypothesis | Reference | sacreBLEU | terbo |
|---|---|---|---|---|
| References are normalized twice ([#324](https://github.com/mjpost/sacrebleu/issues/324)) | `It is James's.` | `It is James's.` | 40 | 0 |
| Words hyphenated across lines are not joined | `a good trans-⏎lation` | `a good translation` | 66.7 | 0 |
| Runs of kana are not split off ([#314](https://github.com/mjpost/sacrebleu/pull/314)) | `カメラです` | `カメラでした` | 100 | 50 |
| `<skipped>` tags are kept | `a <skipped> b` | `a b` | 150 | 0 |

Effect on WMT system scores, with `asian_support=True` for Chinese and Japanese:

| Languages | Systems | Mean, sacreBLEU | Mean, terbo | Largest change | Same ranking |
|---|---|---|---|---|---|
| en-ja | 15 | 60.83 | 57.03 | 4.79 | no |
| cs-en | 11 | 31.46 | 31.46 | 0.0015 | yes |
| en-de | 9 | 37.77 | 37.77 | 0.0005 | yes |
| de-en | 19 | 36.93 | 36.93 | 0 | yes |
| en-zh | 13 | 27.96 | 27.96 | 0 | yes |

### Limits

`translation_edit_rate` accepts lists of strings only. Subclasses that override tokenization or
segment statistics are scored by the sacreBLEU code, at its speed.

## chrF

`CHRF` returns the statistics of sacreBLEU for every segment, tested on 30,088 WMT segments and on
random inputs. There is nothing to correct.

## How it works

sacreBLEU recomputes a beam-limited edit distance, cell by cell, for every phrase it tries to move.
terbo stores a matrix row as two 64-bit masks and computes it with a few instructions. It skips
moves that provably cannot beat the best one found, and stops evaluating a move once it falls behind.

For chrF, the n-grams of the hypothesis form a trie. One walk of a reference through it counts the
matches of all orders.

## Development

```sh
maturin develop --release
python -m pytest tests
python tests/fuzz.py 60
```

Apache-2.0. The tokenizer and the search follow sacreBLEU, copyright 2020 Memsource.
