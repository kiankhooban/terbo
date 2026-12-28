"""sacreBLEU TER with the tokenizer and the edit search in Rust."""

from typing import Optional, Sequence

from sacrebleu.metrics import TER as _SacrebleuTER

from ._core import References, translation_edit_rate

__all__ = ["TER", "translation_edit_rate"]


class TER(_SacrebleuTER):
    """Drop-in replacement for `sacrebleu.metrics.TER`.

    :param fix_tokenizer: Follow the original Tercom where the sacreBLEU normalization differs:
        references are normalized once, words hyphenated across lines are joined, runs of kana are
        split off and `<skipped>` tags are dropped. Only affects `normalized=True`. Scores can
        differ from sacreBLEU, so the signature then says `tok:tercom-fixed`.
    :param threads: Number of threads. By default chosen from the input size and the CPU count.
    """

    def __init__(self, normalized: bool = False,
                 no_punct: bool = False,
                 asian_support: bool = False,
                 case_sensitive: bool = False,
                 references: Optional[Sequence[Sequence[str]]] = None,
                 threads: Optional[int] = None,
                 fix_tokenizer: bool = False):
        if threads is not None and threads < 1:
            raise ValueError("threads must be at least 1")
        self.threads = threads
        self.fix_tokenizer = fix_tokenizer
        super().__init__(normalized, no_punct, asian_support, case_sensitive, references)
        if fix_tokenizer:
            self.tokenizer_signature = "tercom-fixed"

    def _cache_references(self, references: Sequence[Sequence[str]]) -> References:
        segments = [[ref for ref in refs if ref is not None] for refs in zip(*references)]
        counts = {len(refs) for refs in segments}
        self.num_refs = counts.pop() if len(counts) == 1 else -1
        return References(segments, self.normalized, self.no_punct, self.asian_support,
                          self.case_sensitive, self.fix_tokenizer, self.threads)

    def _extract_corpus_statistics(self, hypotheses: Sequence[str],
                                   references: Optional[Sequence[Sequence[str]]]):
        if references:
            ref_cache = self._cache_references(references)
        elif self._ref_cache:
            ref_cache = self._ref_cache
        else:
            raise RuntimeError("No references provided and the cache is empty.")
        return ref_cache.score(hypotheses, self.threads)
