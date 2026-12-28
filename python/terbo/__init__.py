"""sacreBLEU TER with the tokenizer and the edit search in Rust."""

from operator import index
from typing import Optional, Sequence

from sacrebleu.metrics import TER as _SacrebleuTER
from sacrebleu.tokenizers.tokenizer_ter import TercomTokenizer

from ._core import References, translation_edit_rate

__all__ = ["TER", "translation_edit_rate"]

_HOOKS = ("_preprocess_segment", "_extract_reference_info", "_compute_segment_statistics")


class TER(_SacrebleuTER):
    """Drop-in replacement for `sacrebleu.metrics.TER`.

    Subclasses that override the tokenization or the segment statistics, and instances with
    another tokenizer, are scored by the sacreBLEU code at its speed.

    :param threads: Number of threads. By default chosen from the input size and the CPU count.
    :param sacrebleu_compat: Repeat the errors of the sacreBLEU normalization. By default,
        `normalized=True` follows the original Tercom instead: references are normalized once,
        words hyphenated across lines are joined, runs of kana are split off and `<skipped>` tags
        are dropped. These scores can differ from sacreBLEU, so their signature says
        `tok:tercom-fixed`. Without `normalized` this option changes nothing.
    """

    def __init__(self, normalized: bool = False,
                 no_punct: bool = False,
                 asian_support: bool = False,
                 case_sensitive: bool = False,
                 references: Optional[Sequence[Sequence[str]]] = None,
                 threads: Optional[int] = None,
                 sacrebleu_compat: bool = False):
        if threads is not None and index(threads) < 1:
            raise ValueError("threads must be at least 1")
        self._threads = threads
        self._fixed = bool(normalized) and not sacrebleu_compat
        super().__init__(normalized, no_punct, asian_support, case_sensitive, references)
        if self._fixed:
            self.tokenizer_signature = "tercom-fixed"

    def _is_customized(self) -> bool:
        customized = type(self.tokenizer) is not TercomTokenizer or any(
            getattr(type(self), hook) is not getattr(_SacrebleuTER, hook) for hook in _HOOKS)
        if customized and self._fixed:
            raise TypeError("custom tokenization or statistics with normalized=True need sacrebleu_compat=True")
        return customized

    def _cache_references(self, references: Sequence[Sequence[str]]):
        if self._is_customized():
            return super()._cache_references(references)
        segments = [[ref for ref in refs if ref is not None] for refs in zip(*references)]
        counts = {len(refs) for refs in segments}
        self.num_refs = counts.pop() if len(counts) == 1 else -1
        # Like sacreBLEU, use the options the tokenizer was created with.
        options = self.tokenizer
        return References(segments, bool(options._normalized), bool(options._no_punct),
                          bool(options._asian_support), bool(options._case_sensitive),
                          self._fixed, self._threads)

    def _extract_corpus_statistics(self, hypotheses: Sequence[str],
                                   references: Optional[Sequence[Sequence[str]]]):
        if self._is_customized():
            return super()._extract_corpus_statistics(hypotheses, references)
        if references:
            ref_cache = self._cache_references(references)
        elif self._ref_cache:
            ref_cache = self._ref_cache
        else:
            raise RuntimeError("No references provided and the cache is empty.")
        return ref_cache.score(list(hypotheses), self._threads)
