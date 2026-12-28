"""TER and chrF of sacreBLEU, computed in Rust."""

import logging
from importlib.metadata import version
from operator import index
from typing import Any, Optional, Sequence

import sacrebleu
from sacrebleu.metrics.chrf import CHRF as _SacrebleuCHRF
from sacrebleu.metrics.ter import TER as _SacrebleuTER
from sacrebleu.tokenizers.tokenizer_ter import TercomTokenizer

from ._core import ChrfReferences, References, translation_edit_rate

__all__ = ["CHRF", "TER", "patch_sacrebleu", "translation_edit_rate"]
__version__ = version("terbo")

_logger = logging.getLogger("terbo")

_HOOKS = ("_preprocess_segment", "_extract_reference_info", "_compute_segment_statistics")


def _overrides(metric: Any, base: type, hooks: Sequence[str]) -> bool:
    return any(hook in vars(metric) or getattr(type(metric), hook) is not getattr(base, hook)
               for hook in hooks)


def _check_threads(threads: Optional[int]) -> Optional[int]:
    if threads is not None and index(threads) < 1:
        raise ValueError("threads must be at least 1")
    return threads


def _warn_lengths(what: str, lengths: Sequence[int]) -> None:
    if len(set(lengths)) > 1:
        _logger.warning("%s have different lengths %s: only the first %d segments are scored",
                        what, sorted(set(lengths)), min(lengths))


class _RustMetric:
    """Replaces the statistics of a sacreBLEU metric unless they are customized."""

    _threads: Optional[int]
    _ref_cache: Any

    def _is_customized(self) -> bool:
        raise NotImplementedError

    def _load(self, segments: list[list[str]]) -> Any:
        raise NotImplementedError

    def _score(self, ref_cache: Any, hypotheses: list[str]) -> Any:
        raise NotImplementedError

    def _cache_references(self, references: Sequence[Sequence[str]]) -> Any:
        if any(isinstance(stream, str) for stream in references):
            raise TypeError("references must be a list of reference streams, each a list with one "
                            "string per segment: [[ref1, ref2, ...]]")
        _warn_lengths("reference streams", [len(stream) for stream in references])
        if self._is_customized():
            return super()._cache_references(references)  # type: ignore[misc]
        segments = [[ref for ref in refs if ref is not None] for refs in zip(*references)]
        counts = {len(refs) for refs in segments}
        self.num_refs = counts.pop() if len(counts) == 1 else -1
        return self._load(segments)

    def _extract_corpus_statistics(self, hypotheses: Sequence[str],
                                   references: Optional[Sequence[Sequence[str]]]) -> Any:
        if self._is_customized():
            return super()._extract_corpus_statistics(hypotheses, references)  # type: ignore[misc]
        if references:
            ref_cache = self._cache_references(references)
        elif self._ref_cache:
            ref_cache = self._ref_cache
        else:
            raise RuntimeError("No references provided and the cache is empty.")
        hypotheses = list(hypotheses)
        _warn_lengths("hypotheses and references", [len(hypotheses), len(ref_cache)])
        return self._score(ref_cache, hypotheses)


class TER(_RustMetric, _SacrebleuTER):
    """`sacrebleu.metrics.TER` with the same scores, except that `normalized=True` is corrected.

    Pass `sacrebleu_compat=True` to get the scores of sacreBLEU there too. Metrics with overridden
    tokenization or segment statistics or with another tokenizer are scored by the sacreBLEU code at
    its speed, which for `normalized=True` also needs `sacrebleu_compat=True`.

    :param threads: Number of threads. By default chosen from the input size and the CPU count.
    :param sacrebleu_compat: Repeat the errors of the sacreBLEU normalization. By default,
        `normalized=True` follows the original Tercom instead: references are normalized once,
        words hyphenated across lines are joined, runs of kana are split off and `<skipped>` tags
        are dropped. These scores can differ from sacreBLEU, so their signature says
        `tok:tercom-fixed-1`. Without `normalized` this option changes nothing.
    """

    def __init__(self, normalized: bool = False,
                 no_punct: bool = False,
                 asian_support: bool = False,
                 case_sensitive: bool = False,
                 references: Optional[Sequence[Sequence[str]]] = None,
                 threads: Optional[int] = None,
                 sacrebleu_compat: bool = False):
        self._threads = _check_threads(threads)
        self._fixed = bool(normalized) and not sacrebleu_compat
        super().__init__(normalized, no_punct, asian_support, case_sensitive, references)
        if self._fixed:
            self.tokenizer_signature = "tercom-fixed-1"

    def _is_customized(self) -> bool:
        customized = type(self.tokenizer) is not TercomTokenizer or _overrides(
            self, _SacrebleuTER, _HOOKS)
        if customized and self._fixed:
            raise TypeError("custom tokenization or statistics with normalized=True need sacrebleu_compat=True")
        return customized

    def _load(self, segments: list[list[str]]) -> Any:
        # Like sacreBLEU, use the options the tokenizer was created with.
        options = self.tokenizer
        return References(segments, bool(options._normalized), bool(options._no_punct),
                          bool(options._asian_support), bool(options._case_sensitive),
                          self._fixed, self._threads)

    def _score(self, ref_cache: Any, hypotheses: list[str]) -> Any:
        return ref_cache.score(hypotheses, self._threads)


class CHRF(_RustMetric, _SacrebleuCHRF):
    """`sacrebleu.metrics.CHRF` with the same scores.

    Metrics that override the n-gram extraction or the statistics are scored by the sacreBLEU
    code at its speed.

    :param threads: Number of threads. By default chosen from the input size and the CPU count.
    """

    def __init__(self, char_order: int = _SacrebleuCHRF.CHAR_ORDER,
                 word_order: int = _SacrebleuCHRF.WORD_ORDER,
                 beta: int = _SacrebleuCHRF.BETA,
                 lowercase: bool = False,
                 whitespace: bool = False,
                 eps_smoothing: bool = False,
                 references: Optional[Sequence[Sequence[str]]] = None,
                 threads: Optional[int] = None):
        self._threads = _check_threads(threads)
        super().__init__(char_order, word_order, beta, lowercase, whitespace, eps_smoothing, references)

    def _is_customized(self) -> bool:
        return self.char_order + self.word_order < 1 or min(self.char_order, self.word_order) < 0 \
            or self._PUNCTS is not _SacrebleuCHRF._PUNCTS or _overrides(
                self, _SacrebleuCHRF,
                (*_HOOKS, "_remove_punctuation", "_get_match_statistics", "_compute_f_score"))

    def _load(self, segments: list[list[str]]) -> Any:
        return ChrfReferences(segments, bool(self.lowercase))

    def _score(self, ref_cache: Any, hypotheses: list[str]) -> Any:
        return ref_cache.score(hypotheses, self.char_order, self.word_order, bool(self.whitespace),
                               float(self.beta ** 2), bool(self.eps_smoothing), self._threads)

    def _aggregate_and_compute(self, stats: list[list[int]]) -> Any:
        if len(stats) > 1 and not self._is_customized():
            stats = [[sum(counts) for counts in zip(*stats)]]
        return super()._aggregate_and_compute(stats)


class _CompatTER(TER):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **{"sacrebleu_compat": True, **kwargs})


def patch_sacrebleu() -> None:
    """Make sacreBLEU itself use terbo: `sacrebleu.corpus_ter`, `sacrebleu.TER` and the like.

    Scores stay those of sacreBLEU, `normalized=True` included. Affects the whole process. Modules
    that ran `from sacrebleu import TER` earlier keep the original class.
    """
    for name, metric in (("TER", _CompatTER), ("CHRF", CHRF)):
        defined_in = getattr(sacrebleu.metrics, name.lower())
        for module in (sacrebleu, sacrebleu.metrics, sacrebleu.compat, defined_in):
            setattr(module, name, metric)
        sacrebleu.metrics.METRICS[name] = metric
