# terbo

The [Translation Edit Rate](https://aclanthology.org/2006.amta-papers.25/) of
[sacreBLEU](https://github.com/mjpost/sacrebleu), rewritten in Rust. Same scores, hundreds to
thousands of times faster.

```python
from terbo import TER

TER().corpus_score(hypotheses, [references])
```

`terbo.TER` subclasses `sacrebleu.metrics.TER`: options, signatures, cached references, bootstrap
resampling and paired significance tests work as before.

## Speed

One WMT system output against two references, on an Intel i3-6006U (2 cores, 4 threads).
Documents are 10 sentences joined together. sacreBLEU 2.6.0 ran once, terbo is the best of 10 runs.

| Input | sacreBLEU | terbo, 1 thread | terbo, 4 threads | Speedup |
|---|---|---|---|---|
| en-de, 2037 sentences | 7.3 s | 28.0 ms | 16.0 ms | 262x / 459x |
| cs-en, 1448 sentences | 11.4 s | 22.6 ms | 11.6 ms | 502x / 980x |
| en-zh, 2037 sentences, normalized | 77.8 s | 66.5 ms | 33.2 ms | 1169x / 2344x |
| en-de, 204 documents | 414 s | 83.1 ms | 40.2 ms | 4985x / 10313x |
| cs-en, 145 documents | 939 s | 99.6 ms | 48.9 ms | 9424x / 19208x |

Reproduce with `python bench/bench.py DATA --sacrebleu`. The last rows take sacreBLEU many minutes.

## Same scores

sacreBLEU is the reference: segment statistics are compared for equality, not within a tolerance.
Differential tests cover 94,742 segments from 67 WMT21 and WMT22 systems and random and targeted
word lists. The sacreBLEU version is pinned because a change to its TER would need the same change
here.

`translation_edit_rate` accepts lists of strings only. Subclasses that override tokenization or
segment statistics are scored by the sacreBLEU code, at its speed.

## `fix_tokenizer`

With `normalized=True`, sacreBLEU differs from the original
[Tercom](https://github.com/jhclark/tercom) in four ways:

- References are normalized twice, so `It is James's.` scores 40 against itself
  ([#324](https://github.com/mjpost/sacrebleu/issues/324)).
- A hyphen is removed at the start of a line instead of at the end, so words hyphenated across
  lines are not joined.
- Runs of hiragana and katakana are not split off
  ([#314](https://github.com/mjpost/sacrebleu/pull/314)).
- `<skipped>` tags are kept.

`TER(normalized=True, fix_tokenizer=True)` follows Tercom. Its tokens equal those of the Java
tokenizer on 236,610 texts. The scores are not comparable with sacreBLEU, so the signature says
`tok:tercom-fixed`.

## How it works

sacreBLEU recomputes a beam-limited edit distance, cell by cell, for every phrase it tries to move.
terbo stores a matrix row as two 64-bit masks and computes it with a few instructions. It skips
moves that provably cannot beat the best one found, and stops evaluating a move once it falls behind.

## Development

```sh
maturin develop --release
python -m pytest tests
python tests/fuzz.py 60
```

Apache-2.0. The tokenizer and the search follow sacreBLEU, copyright 2020 Memsource.
