# Changelog

## 0.1.1

- chrF takes 25 to 58% less time.
- TER takes up to 17% less time, most on documents.
- Small inputs use more threads.

Scores are unchanged. chrF can use more memory on segments of millions of characters.

## 0.1.0

- TER and chrF with the scores of sacreBLEU 2.6. TER with `normalized=True` follows Tercom unless
  `sacrebleu_compat=True`.
- `patch_sacrebleu` and the `terbo` command.
