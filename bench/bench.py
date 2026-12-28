"""Best-of-10 timings on WMT data: python bench/bench.py DATA [--sacrebleu]

DATA is the output of bench/data.py. With --sacrebleu, sacreBLEU is timed once per row, which takes
many minutes for TER on documents."""
import json
import sys
import time
from pathlib import Path

from sacrebleu.metrics import CHRF, TER

import terbo

NORMALIZED = {"normalized": True, "asian_support": True}
ROWS = [
    (TER, "wmt22.en-de", {}), (TER, "wmt22.cs-en", {}), (TER, "wmt22.en-zh", NORMALIZED),
    (CHRF, "wmt22.en-de", {}), (CHRF, "wmt22.en-de", {"word_order": 2}), (CHRF, "wmt22.en-zh", {}),
]


def best(run, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return min(times) * 1e3


if __name__ == "__main__":
    for base, name, options in ROWS:
        data = json.loads((Path(sys.argv[1]) / f"{name}.json").read_text(encoding="utf-8"))
        refs, hyps = list(data["refs"].values()), list(data["sys"].values())[0]
        docs = [" ".join(hyps[i:i + 10]) for i in range(0, len(hyps), 10)]
        doc_refs = [[" ".join(r[i:i + 10]) for i in range(0, len(r), 10)] for r in refs]
        for unit, h, r in (("sentences", hyps, refs), ("documents", docs, doc_refs)):
            compat = {"sacrebleu_compat": True} if base is TER else {}
            line = f"{base.__name__:4} {name[6:]} {unit} {options}".ljust(75)
            times = [best(lambda: getattr(terbo, base.__name__)(**options, **compat, threads=t).corpus_score(h, r), 10)
                     for t in (1, 4)]
            line += f"{times[0]:7.1f} ms, 4 threads {times[1]:7.1f} ms"
            if "--sacrebleu" in sys.argv:
                original = best(lambda: base(**options).corpus_score(h, r), 1)
                line += f", sacrebleu {original:9.0f} ms, {original / times[0]:.0f}x / {original / times[1]:.0f}x"
            print(line, flush=True)
